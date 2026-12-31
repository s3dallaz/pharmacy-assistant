"""Phase 6: the Telegram bot, for customers and for the pharmacist.

Run with: python -m pharmacy_bot.bot
"""

import asyncio
import html
import logging
import re
import sys
from collections import Counter, defaultdict
from datetime import timedelta

if __name__ == "__main__":
    # Printed before the slow imports below, so the terminal does not look frozen.
    print("Starting. This can take a minute or two, wait for 'The bot is running'...", flush=True)

from telegram import BotCommand, Message, Update
from telegram.constants import ChatAction, ParseMode
from telegram.error import Forbidden, TelegramError
from telegram.ext import (
    Application,
    ApplicationBuilder,
    CommandHandler,
    ContextTypes,
    MessageHandler,
    filters,
)

from .assistant import Assistant, AssistantUnavailable, build_assistant
from .catalog import CatalogError
from .config import load_settings, missing_keys
from .questions import Question

log = logging.getLogger(__name__)

MAX_QUESTION_LENGTH = 800
MAX_SHOWN = 10  # questions sent for one /pending
MAX_CARD_LENGTH = 3000  # Telegram allows 4096 per message

WELCOME = (
    "أهلا بك 👋\n"
    "أنا المساعد الآلي للصيدلية. اسألني عن منتجات الشعر والبشرة قبل زيارتك: "
    "ما المناسب لك، وطريقة الاستخدام، والسعر.\n\n"
    "إذا احتاج سؤالك رأي الصيدلي سأرسله له، ثم أرسل لك إجابته هنا.\n"
    "من فضلك لا ترسل بيانات شخصية مثل اسمك الكامل أو عنوانك.\n\n"
    "/new لبدء محادثة جديدة"
)
PHARMACIST_HELP = (
    "أهلا دكتور 👋\n"
    "/pending عرض الأسئلة المنتظرة وعددها\n"
    "للإجابة: اعمل رد (Reply) على رسالة السؤال واكتب إجابتك، وسأرسلها للعميل.\n"
    "/unsave 12 حذف الإجابة المحفوظة للسؤال رقم 12\n"
    "/test ثم سؤال: لتجربة المساعد كأنك عميل"
)
BUSY = "الخدمة مشغولة حاليا. حاول مرة أخرى بعد دقيقة من فضلك 🙏"
TEXT_ONLY = "أستطيع قراءة الرسائل المكتوبة فقط. اكتب سؤالك من فضلك."
TOO_LONG = "الرسالة طويلة. اكتب سؤالك باختصار من فضلك."
REPLY_HINT = "لم أعرف أي سؤال تقصد. اعمل رد (Reply) على السؤال الذي تجيب عليه."


def format_card(group: list[Question]) -> str:
    """One waiting question as Telegram HTML, with its other wordings if it was repeated."""
    first = group[0]
    main = (first.topic if len(group) > 1 else None) or first.text
    # The number is needed: it tells the bot which question a reply belongs to.
    card = f"❓ <b>سؤال #{first.number}</b>\n\n{html.escape(main)}"
    if len(group) == 1:
        return card

    lines, hidden, length = [], 0, 0
    for text, times in Counter(" ".join(q.text.split()) for q in group).items():
        line = f"• {html.escape(text)}" + (f" (×{times})" if times > 1 else "")
        length += len(line)
        if length > MAX_CARD_LENGTH:
            hidden += times
        else:
            lines.append(line)
    if hidden:
        lines.append(f"• وأسئلة أخرى: {hidden}")
    wordings = "\n".join(lines)
    return (
        f"{card}\n\n🔁 <b>الأسئلة المتكررة ({len(group)})</b>\n"
        f"<blockquote expandable>{wordings}</blockquote>"
    )


class PharmacyBot:
    def __init__(self, assistant: Assistant, pharmacist_chat_id: int | None):
        self.assistant = assistant
        self.pharmacist_chat_id = pharmacist_chat_id
        # One message at a time per customer, while different customers are served together.
        self._locks: dict[int, asyncio.Lock] = defaultdict(asyncio.Lock)
        # Messages of the pharmacist's own /test questions -> question number.
        self._test_messages: dict[int, int] = {}
        self._grouping = asyncio.Lock()

    def register(self, app: Application, reminder_hours: float) -> None:
        pharmacist = filters.Chat([self.pharmacist_chat_id] if self.pharmacist_chat_id else [])
        new = filters.UpdateType.MESSAGE  # ignore edits of old messages
        app.add_handlers(
            [
                CommandHandler(["start", "help"], self.start, new),
                CommandHandler("id", self.show_id, new),
                CommandHandler("new", self.new_chat, new),
                CommandHandler("pending", self.show_pending, new & pharmacist),
                CommandHandler("unsave", self.unsave, new & pharmacist),
                CommandHandler("test", self.test, new & pharmacist),
                MessageHandler(new & pharmacist & filters.TEXT & ~filters.COMMAND, self.pharmacist_text),
                MessageHandler(new & ~pharmacist & filters.TEXT & ~filters.COMMAND, self.customer_text),
                MessageHandler(new & ~pharmacist & ~filters.TEXT & ~filters.StatusUpdate.ALL, self.not_text),
            ]
        )
        app.add_error_handler(self.on_error)
        if self.pharmacist_chat_id:
            every = timedelta(hours=reminder_hours)
            app.job_queue.run_repeating(self.remind, interval=every, first=every)

    # --- everyone ---

    async def start(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        is_pharmacist = update.effective_chat.id == self.pharmacist_chat_id
        await update.message.reply_text(PHARMACIST_HELP if is_pharmacist else WELCOME)

    async def show_id(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        await update.message.reply_text(str(update.effective_chat.id))

    async def new_chat(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        chat_id = update.effective_chat.id
        async with self._locks[chat_id]:
            await asyncio.to_thread(self.assistant.forget, chat_id)
        await update.message.reply_text("بدأنا محادثة جديدة. كيف أساعدك؟")

    # --- customers ---

    async def customer_text(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        await self._ask(update.message, update.message.text)

    async def not_text(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        await update.message.reply_text(TEXT_ONLY)

    async def _ask(self, message: Message, text: str) -> None:
        if len(text) > MAX_QUESTION_LENGTH:
            await message.reply_text(TOO_LONG)
            return
        async with self._locks[message.chat_id]:
            await message.chat.send_action(ChatAction.TYPING)
            try:
                # The model call blocks, so it runs in a thread and the bot stays responsive.
                reply = await asyncio.to_thread(self.assistant.reply, message.chat_id, text)
            except AssistantUnavailable as error:
                log.error("Model call failed: %r", error.__cause__)
                await message.reply_text(BUSY)
                return
            sent = await message.reply_text(reply.text)
            if reply.question_id and message.chat_id == self.pharmacist_chat_id:
                self._test_messages[message.message_id] = reply.question_id
                self._test_messages[sent.message_id] = reply.question_id

    # --- the pharmacist ---

    async def show_pending(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        await self._send_pending(update.message)

    async def _send_pending(self, message: Message) -> None:
        await message.chat.send_action(ChatAction.TYPING)
        async with self._grouping:
            await asyncio.to_thread(self.assistant.group_pending)
        groups = self.assistant.questions.pending_groups()
        if not groups:
            await message.reply_text("لا توجد أسئلة منتظرة ✅")
            return
        messages = sum(len(group) for group in groups)
        text = f"📋 الأسئلة المنتظرة: {len(groups)}"
        if messages > len(groups):
            text += f" (من {messages} رسائل عملاء)"
        text += "\nاعمل رد (Reply) على السؤال، وستصل إجابتك لكل من سأله."
        if len(groups) > MAX_SHOWN:
            text += f"\nهذه أقدم {MAX_SHOWN}. بعد الإجابة عليها اكتب /pending للباقي."
        await message.reply_text(text)
        for group in groups[:MAX_SHOWN]:
            await message.reply_text(format_card(group), parse_mode=ParseMode.HTML)

    async def pharmacist_text(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        message = update.message
        number = self._question_number(message.reply_to_message, context.bot.id)
        if number is None:
            # Never guess: the text would go to a customer.
            await message.reply_text(REPLY_HINT)
            await self._send_pending(message)
            return

        group = self.assistant.questions.claim(number, message.text)
        if not group:
            await message.reply_text("تمت الإجابة على هذا السؤال من قبل.")
            return
        await message.chat.send_action(ChatAction.TYPING)

        # A customer who asked twice gets one message.
        by_customer: dict[int, list[Question]] = defaultdict(list)
        for question in group:
            by_customer[question.chat_id].append(question)
        results = Counter()
        for asked in by_customer.values():
            results[await self._deliver(asked, message.text, context)] += 1

        saved = False
        if results["sent"]:
            saved = await asyncio.to_thread(self.assistant.save_for_reuse, group, message.text)
        await message.reply_text(self._delivery_note(results, saved, number))

    async def _deliver(self, asked: list[Question], answer: str, context: ContextTypes.DEFAULT_TYPE) -> str:
        """Send the answer to one customer. Returns "sent", "blocked" or "failed"."""
        questions, last = self.assistant.questions, asked[-1]
        # The quote comes first, because the customer may have asked hours ago.
        text = f"👨‍⚕️ رد الصيدلي على سؤالك:\n«{last.text[:200]}»\n\n{answer}"
        try:
            await context.bot.send_message(last.chat_id, text)
        except Forbidden:
            for question in asked:
                questions.set_status(question.id, "undeliverable")
            return "blocked"
        except TelegramError:
            log.exception("Could not deliver the answer to question %s", last.id)
            for question in asked:
                questions.set_status(question.id, "pending")
            return "failed"
        async with self._locks[last.chat_id]:
            await asyncio.to_thread(self.assistant.remember_answer, last, answer)
        return "sent"

    @staticmethod
    def _delivery_note(results: Counter, saved: bool, number: int) -> str:
        lines = []
        if results["sent"] == 1:
            lines.append("✅ تم إرسال إجابتك للعميل.")
        elif results["sent"]:
            lines.append(f"✅ تم إرسال إجابتك لكل من سأل. عدد العملاء: {results['sent']}")
        if results["blocked"]:
            lines.append(f"🚫 عملاء أوقفوا المحادثة مع البوت ولم تصلهم الإجابة: {results['blocked']}")
        if results["failed"]:
            lines.append(
                f"⚠️ لم تصل الإجابة بسبب خطأ في الإرسال. عدد العملاء: {results['failed']}\n"
                "السؤال ما زال منتظرا لهم، اعمل رد عليه مرة أخرى."
            )
        if saved:
            lines.append(f"💾 حفظتها للأسئلة المشابهة. للحذف: /unsave {number}")
        return "\n".join(lines)

    def _question_number(self, original: Message | None, bot_id: int) -> int | None:
        """Which question the pharmacist replied to, if any."""
        if original is None:
            return None
        if original.message_id in self._test_messages:
            question = self.assistant.questions.get(self._test_messages[original.message_id])
            return question.number if question else None
        if original.from_user and original.from_user.id == bot_id:
            if match := re.match(r"(?:❓ )?سؤال #(\d+)", original.text or ""):
                return int(match.group(1))
        return None

    async def unsave(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if len(context.args) != 1 or not context.args[0].isdecimal():
            await update.message.reply_text("اكتب رقم السؤال، مثل: /unsave 12")
            return
        removed = await asyncio.to_thread(self.assistant.remove_saved_answer, int(context.args[0]))
        await update.message.reply_text("تم حذف الإجابة المحفوظة." if removed else "لا توجد إجابة محفوظة بهذا الرقم.")

    async def test(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not context.args:
            await update.message.reply_text("اكتب السؤال بعد الأمر، مثل: /test عندي قشرة")
            return
        await self._ask(update.message, " ".join(context.args))

    async def remind(self, context: ContextTypes.DEFAULT_TYPE) -> None:
        count = len(self.assistant.questions.pending())
        if count:
            await context.bot.send_message(
                self.pharmacist_chat_id, f"⏳ لديك أسئلة منتظرة من العملاء: {count}\nاكتب /pending لعرضها."
            )

    async def on_error(self, update: object, context: ContextTypes.DEFAULT_TYPE) -> None:
        log.error("Unexpected error", exc_info=context.error)


async def _set_menu(app: Application) -> None:
    await app.bot.set_my_commands([BotCommand("start", "تعريف بالمساعد"), BotCommand("new", "محادثة جديدة")])


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    # httpx logs full addresses, and Telegram's contain the secret bot token.
    logging.getLogger("httpx").setLevel(logging.WARNING)

    settings = load_settings()
    if missing := missing_keys(settings, telegram=True):
        sys.exit(f"Fill in these values in the .env file first: {', '.join(missing)}")
    try:
        assistant = build_assistant(settings)
    except CatalogError as error:
        sys.exit(str(error))
    if not settings.pharmacist_chat_id:
        log.warning("PHARMACIST_CHAT_ID is not set: questions are stored, but nobody can answer them yet")

    app = (
        ApplicationBuilder()
        .token(settings.telegram_token)
        .concurrent_updates(True)
        .post_init(_set_menu)
        .build()
    )
    PharmacyBot(assistant, settings.pharmacist_chat_id).register(app, settings.reminder_hours)
    log.info("The bot is running. Press Ctrl+C to stop it.")
    app.run_polling(allowed_updates=[Update.MESSAGE])


if __name__ == "__main__":
    main()
