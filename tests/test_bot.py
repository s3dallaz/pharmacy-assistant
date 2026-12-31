"""The real Telegram library with a fake network: full conversations, nothing is really sent."""

import itertools
import json
from datetime import datetime, timezone

import pytest
from telegram import Update
from telegram.ext import ApplicationBuilder
from telegram.request import BaseRequest

from pharmacy_bot.assistant import WAITING, Assistant, AssistantUnavailable, Reply
from pharmacy_bot.bot import (
    BUSY,
    MAX_SHOWN,
    PHARMACIST_HELP,
    REPLY_HINT,
    TEXT_ONLY,
    TOO_LONG,
    WELCOME,
    PharmacyBot,
    format_card,
)
from pharmacy_bot.questions import QuestionStore

BOT_ID, CUSTOMER, PHARMACIST = 999, 1, 50
BOT_USER = {"id": BOT_ID, "is_bot": True, "first_name": "bot", "username": "pharmabot"}


class FakeTelegram(BaseRequest):
    def __init__(self):
        self.sent = []  # (chat id, text)
        self.fail = {}  # chat id -> (http status, description)

    read_timeout = 1

    async def initialize(self): ...
    async def shutdown(self): ...

    async def do_request(self, url, method, request_data=None, **kwargs):
        name = url.rsplit("/", 1)[-1]
        data = request_data.parameters if request_data else {}
        if name == "getMe":
            return self._ok(BOT_USER)
        if name != "sendMessage":
            return self._ok(True)
        chat_id = int(data["chat_id"])
        if chat_id in self.fail:
            status, text = self.fail[chat_id]
            return status, json.dumps({"ok": False, "error_code": status, "description": text}).encode()
        self.sent.append((chat_id, data["text"]))
        self.last = message(chat_id, data["text"], BOT_USER)
        return self._ok(self.last)

    @staticmethod
    def _ok(result):
        return 200, json.dumps({"ok": True, "result": result}).encode()


message_ids = itertools.count(1)


def message(chat_id, text, sender=None, **extra):
    sender = sender or {"id": chat_id, "is_bot": False, "first_name": "x"}
    body = {"message_id": next(message_ids), "date": int(datetime.now(timezone.utc).timestamp()),
            "chat": {"id": chat_id, "type": "private"}, "from": sender, **extra}
    if text is not None:
        body["text"] = text
        if text.startswith("/"):
            body["entities"] = [{"type": "bot_command", "offset": 0, "length": len(text.split()[0])}]
    return body


class FakeAssistant:
    """Escalates messages that contain "?", answers the rest."""

    def __init__(self):
        self.questions = QuestionStore(":memory:")
        self.remembered, self.reused, self.saves, self.down = [], [], True, False

    def reply(self, chat_id, text):
        if self.down:
            raise AssistantUnavailable
        if "?" in text:
            return Reply("ask_pharmacist", WAITING, self.questions.add(chat_id, text, "ملخص", "سياق", False))
        return Reply("answer", f"رد على {text}")

    def group_pending(self):
        """Same first word = same question."""
        first = {}
        for q in self.questions.pending():
            number = first.setdefault(q.text.split()[0], q.id)
            self.questions.set_group(q.id, number, "سؤال موحد <1>?")

    def remember_answer(self, question, answer):
        self.remembered.append((question.chat_id, answer))

    def save_for_reuse(self, group, answer):
        self.reused.append(([q.id for q in group], answer))
        return self.saves

    def remove_saved_answer(self, question_id):
        return question_id == 1

    def forget(self, chat_id): ...


class Chat:
    def __init__(self, app, bot, net, assistant):
        self.app, self.bot, self.net, self.assistant = app, bot, net, assistant

    async def send(self, chat_id, text, **extra):
        """Send one message to the bot and return what it sent back."""
        before = len(self.net.sent)
        update = {"update_id": 1, "message": message(chat_id, text, **extra)}
        await self.app.process_update(Update.de_json(update, self.app.bot))
        return self.net.sent[before:]

    async def answer(self, question_text, text):
        return await self.send(PHARMACIST, text, reply_to_message=message(PHARMACIST, question_text, BOT_USER))


@pytest.fixture
async def chat():
    net, assistant = FakeTelegram(), FakeAssistant()
    app = ApplicationBuilder().token(f"{BOT_ID}:x").request(net).get_updates_request(FakeTelegram()).build()
    bot = PharmacyBot(assistant, PHARMACIST)
    bot.register(app, reminder_hours=5)
    async with app:
        yield Chat(app, bot, net, assistant)


def test_fake_assistant_matches_the_real_one():
    names = [n for n, value in vars(FakeAssistant).items() if callable(value) and not n.startswith("_")]
    assert len(names) == 6 and all(callable(getattr(Assistant, n)) for n in names)


async def test_customer_gets_an_answer(chat):
    assert await chat.send(CUSTOMER, "/start") == [(CUSTOMER, WELCOME)]
    assert await chat.send(CUSTOMER, "شامبو") == [(CUSTOMER, "رد على شامبو")]


async def test_full_pharmacist_round_trip(chat):
    assert await chat.send(CUSTOMER, "توصيل?") == [(CUSTOMER, WAITING)]

    count, question = await chat.send(PHARMACIST, "/pending")
    assert count[1].startswith("📋 الأسئلة المنتظرة: 1\n")
    assert question == (PHARMACIST, "❓ <b>سؤال #1</b>\n\nتوصيل?")  # only the question, nothing else

    card = "❓ سؤال #1\n\nتوصيل?"  # Telegram returns the text without the formatting
    to_customer, confirmation = await chat.answer(card, "نعم متاح")
    assert to_customer[0] == CUSTOMER
    assert "توصيل?" in to_customer[1] and to_customer[1].endswith("نعم متاح")
    assert "/unsave 1" in confirmation[1]
    assert chat.assistant.remembered == [(CUSTOMER, "نعم متاح")]

    # A second answer to the same question does not reach the customer.
    assert [to for to, _ in await chat.answer(card, "لا")] == [PHARMACIST]
    assert await chat.send(PHARMACIST, "/pending") == [(PHARMACIST, "لا توجد أسئلة منتظرة ✅")]


async def test_customers_cannot_use_pharmacist_commands(chat):
    await chat.send(CUSTOMER, "توصيل?")
    for command in ("/pending", "/unsave 1", "/test x"):
        assert await chat.send(CUSTOMER, command) == []
    # A customer who replies to a copied question text is treated as a customer.
    await chat.send(CUSTOMER, "نعم", reply_to_message=message(CUSTOMER, "سؤال #1", BOT_USER))
    assert len(chat.assistant.questions.pending()) == 1


async def test_blocked_customer(chat):
    await chat.send(CUSTOMER, "توصيل?")
    chat.net.fail[CUSTOMER] = (403, "Forbidden: bot was blocked by the user")
    [(to, text)] = await chat.answer("سؤال #1", "نعم")
    assert to == PHARMACIST and "أوقف" in text
    assert chat.assistant.questions.get(1).status == "undeliverable"


async def test_failed_delivery_keeps_the_question_waiting(chat):
    await chat.send(CUSTOMER, "توصيل?")
    chat.net.fail[CUSTOMER] = (500, "Internal error")
    await chat.answer("سؤال #1", "نعم")
    assert chat.assistant.questions.get(1).status == "pending"
    assert chat.assistant.remembered == chat.assistant.reused == []


async def test_pharmacist_text_without_reply_is_not_sent_to_customers(chat):
    await chat.send(CUSTOMER, "توصيل?")
    for sent in (await chat.send(PHARMACIST, "نعم"), await chat.answer("رسالة أخرى", "نعم")):
        assert {to for to, _ in sent} == {PHARMACIST}
        assert sent[0][1] == REPLY_HINT
        assert "سؤال #1" in sent[2][1]  # the waiting questions are shown right away
    assert len(chat.assistant.questions.pending()) == 1


@pytest.mark.parametrize("reply_to", ["my own /test message", "the waiting message"])
async def test_pharmacist_can_reply_inside_a_test_chat(chat, reply_to):
    await chat.send(CUSTOMER, "سؤال عميل?")
    own = message(PHARMACIST, "/test توصيل?")
    await chat.app.process_update(Update.de_json({"update_id": 1, "message": own}, chat.app.bot))
    waiting = chat.net.last
    assert waiting["text"] == WAITING

    original = own if reply_to.startswith("my") else waiting
    answer, confirmation = await chat.send(PHARMACIST, "نعم متاح", reply_to_message=original)
    assert answer[0] == PHARMACIST and answer[1].endswith("نعم متاح")
    assert "✅" in confirmation[1]
    # Only the test question was answered, not the real customer's.
    assert [q.text for q in chat.assistant.questions.pending()] == ["سؤال عميل?"]


async def test_pharmacist_can_test_as_a_customer(chat):
    assert await chat.send(PHARMACIST, "/test شامبو جاف") == [(PHARMACIST, "رد على شامبو جاف")]
    assert await chat.send(PHARMACIST, "/start") == [(PHARMACIST, PHARMACIST_HELP)]


async def test_unsave(chat):
    assert "تم حذف" in (await chat.send(PHARMACIST, "/unsave 1"))[0][1]
    assert "لا توجد" in (await chat.send(PHARMACIST, "/unsave 2"))[0][1]
    assert "اكتب رقم" in (await chat.send(PHARMACIST, "/unsave"))[0][1]


async def test_problems_get_a_clear_message(chat):
    assert await chat.send(CUSTOMER, "ا" * 900) == [(CUSTOMER, TOO_LONG)]
    voice = {"file_id": "f", "file_unique_id": "u", "duration": 1}
    assert await chat.send(CUSTOMER, None, voice=voice) == [(CUSTOMER, TEXT_ONLY)]
    chat.assistant.down = True
    assert await chat.send(CUSTOMER, "شامبو") == [(CUSTOMER, BUSY)]


async def test_reminder_every_five_hours_only_when_needed(chat):
    [job] = chat.app.job_queue.jobs()
    assert job.job.trigger.interval.total_seconds() == 5 * 3600
    await job.run(chat.app)
    assert chat.net.sent == []
    await chat.send(CUSTOMER, "توصيل?")
    await job.run(chat.app)
    assert chat.net.sent[-1][0] == PHARMACIST and ": 1\n" in chat.net.sent[-1][1]


async def test_many_pending_questions_are_limited(chat):
    for i in range(MAX_SHOWN + 3):
        await chat.send(CUSTOMER, f"س{i}?")
    sent = await chat.send(PHARMACIST, "/pending")
    assert len(sent) == MAX_SHOWN + 1
    assert str(MAX_SHOWN + 3) in sent[0][1]


async def test_bot_works_before_the_pharmacist_is_set():
    app = ApplicationBuilder().token(f"{BOT_ID}:x").request(FakeTelegram()).build()
    PharmacyBot(FakeAssistant(), None).register(app, reminder_hours=5)
    assert app.job_queue.jobs() == ()


async def ask_delivery(chat):
    await chat.send(1, "توصيل للمنازل?")
    await chat.send(2, "توصيل  للبيت <b>?")
    await chat.send(1, "توصيل للبيت <b>?")
    await chat.send(3, "توصيل سريع?")
    await chat.send(4, "مواعيد?")


async def test_repeated_question_is_one_card_and_one_answer(chat):
    await ask_delivery(chat)
    header, card, other = [text for _, text in await chat.send(PHARMACIST, "/pending")]
    assert "المنتظرة: 2 (من 5 رسائل عملاء)" in header
    assert card == (
        "❓ <b>سؤال #1</b>\n\nسؤال موحد &lt;1&gt;?\n\n🔁 <b>الأسئلة المتكررة (4)</b>\n<blockquote expandable>"
        "• توصيل للمنازل?\n• توصيل للبيت &lt;b&gt;? (×2)\n• توصيل سريع?</blockquote>"
    )
    assert "مواعيد?" in other and "المتكررة" not in other

    sent = await chat.answer("❓ سؤال #1\n\n...", "نعم")
    # Every customer once, even the one who asked twice. Customer 4 asked something else.
    assert [to for to, _ in sent] == [1, 2, 3, PHARMACIST]
    assert "عدد العملاء: 3" in sent[-1][1]
    assert chat.assistant.reused == [([1, 2, 3, 4], "نعم")]
    assert [q.text for q in chat.assistant.questions.pending()] == ["مواعيد?"]


async def test_one_failed_delivery_can_be_retried_alone(chat):
    await ask_delivery(chat)
    await chat.send(PHARMACIST, "/pending")
    chat.net.fail = {1: (500, "Internal error"), 2: (403, "Forbidden: bot was blocked by the user")}
    sent = await chat.answer("❓ سؤال #1", "نعم")
    assert [to for to, _ in sent] == [3, PHARMACIST]
    assert "✅" in sent[-1][1] and "🚫" in sent[-1][1] and "⚠️" in sent[-1][1]

    chat.net.fail = {}
    assert [to for to, _ in await chat.answer("❓ سؤال #1", "نعم")] == [1, PHARMACIST]


def test_a_huge_group_still_fits_in_one_message():
    store = QuestionStore(":memory:")
    for i in range(60):
        store.set_group(store.add(i, f"{i} " + "س" * 700, "", "", False), 1, "س؟")
    card = format_card(store.pending_groups()[0])
    assert len(card) < 4096 and "وأسئلة أخرى" in card and card.endswith("</blockquote>")
