"""Phase 4: the agent, its search tool, its memory, and the checks around it."""

import json
import logging
import sqlite3
from dataclasses import dataclass

from langchain.agents import create_agent
from langchain.agents.middleware import ModelCallLimitMiddleware, wrap_model_call
from langchain.chat_models import init_chat_model
from langchain_core.exceptions import OutputParserException
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import (
    AIMessage,
    AnyMessage,
    HumanMessage,
    RemoveMessage,
    ToolMessage,
    trim_messages,
)
from langchain_core.tools import BaseTool, tool
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.sqlite import SqliteSaver

from .catalog import load_products
from .chains import (
    AGENT_PROMPT,
    AgentReply,
    build_grouping_chain,
    build_repair_chain,
    build_reuse_chain,
    reply_parser,
)
from .config import Settings
from .questions import Question, QuestionStore
from .routines import load_routines
from .safety import is_sensitive, is_urgent
from .search import KnowledgeBase, load_embeddings

log = logging.getLogger(__name__)

WAITING = (
    "سؤالك يحتاج رأي الصيدلي، فأرسلته له وفي انتظار إجابته. ⏳\n"
    "سأرسل لك الرد هنا فور وصوله، ويمكنك أيضا سؤاله مباشرة عند زيارة الصيدلية."
)
URGENT = (
    "⚠️ هذه الأعراض قد تكون خطيرة. لا تنتظر الرد هنا: اتصل بالإسعاف أو اذهب إلى أقرب طوارئ الآن، "
    "وتوقف عن استخدام المنتج."
)
MAX_LISTED_NAMES = 100  # a longer list would cost too much in every request
MEMORY_MESSAGES = 14  # how many recent messages the model sees


class AssistantUnavailable(Exception):
    """The language model could not be reached. The customer should try again."""


@dataclass(frozen=True)
class Reply:
    kind: str
    text: str
    question_id: int | None = None


def make_search_tool(kb: KnowledgeBase) -> BaseTool:
    @tool(response_format="content_and_artifact")
    def search_products(query: str, max_price: float | None = None):
        """Search the pharmacy's products, instructions for use and earlier pharmacist answers by meaning.

        Args:
            query: What the customer needs, in Arabic, e.g. "شامبو للشعر الجاف".
            max_price: Only if the customer gave a budget: the highest price.
        """
        found = kb.search(query, max_price)
        if not found:
            return "No results.", []
        ids = [doc.metadata["id"] for doc in found]
        # The text goes to the model. The ids stay with us, to check its sources later.
        return "\n\n".join(f"[{i}]\n{doc.page_content}" for i, doc in zip(ids, found)), ids

    # Customers say "روج" or "كعبي خشن", the list says "تنت" or "تنعيم القدم". Seeing the names lets the
    # model search with the pharmacy's own words.
    names = kb.product_names()
    if len(names) <= MAX_LISTED_NAMES:
        search_products.description += (
            "\n\nIf one of these product names fits the need, use its words in the query. Names only: "
            "always search to get the facts.\n" + "\n".join(names)
        )
    return search_products


@wrap_model_call
def keep_recent_messages(request, handler):
    """Send only recent messages to the model: faster, and uses less of the free quota."""
    recent = trim_messages(
        request.messages,
        strategy="last",
        token_counter=len,  # count messages, not tokens
        max_tokens=MEMORY_MESSAGES,
        start_on="human",
    )
    return handler(request.override(messages=recent))


class Assistant:
    def __init__(
        self,
        model: BaseChatModel,
        kb: KnowledgeBase,
        questions: QuestionStore,
        checkpointer: BaseCheckpointSaver,
    ):
        self.questions = questions
        self._kb = kb
        self._checkpointer = checkpointer
        self._warned: dict[int, set[str]] = {}  # chat -> products whose warning was just shown
        self._repair_chain = build_repair_chain(model)
        self._reuse_chain = build_reuse_chain(model)
        self._grouping_chain = build_grouping_chain(model)
        self._agent = create_agent(
            model,
            tools=[make_search_tool(kb)],
            system_prompt=AGENT_PROMPT,
            middleware=[keep_recent_messages, ModelCallLimitMiddleware(run_limit=4)],
            checkpointer=checkpointer,  # the memory: one saved conversation per chat
        )

    def reply(self, chat_id: int, text: str) -> Reply:
        """Answer one customer message, or pass it to the pharmacist."""
        if is_urgent(text):
            return self._escalate(chat_id, text, "حالة عاجلة: تم توجيه العميل للطوارئ.", True, URGENT)
        if is_sensitive(text):
            return self._escalate(chat_id, text, "", True)

        before = self._messages(chat_id)
        try:
            result = self._agent.invoke({"messages": [HumanMessage(text)]}, self._config(chat_id))
            answer = self._parse(result["messages"][-1])
        except Exception as error:
            self._undo(chat_id, before)
            raise AssistantUnavailable from error

        if answer is None:
            log.warning("Unreadable model output, asking the pharmacist")
            return self._escalate(chat_id, text, "", False, replace_after=before)
        if answer.kind == "ask_pharmacist":
            # The model only escalates; whether it is personal is decided when saving the answer.
            return self._escalate(chat_id, text, answer.summary, False, replace_after=before)
        if answer.kind == "answer" and not answer.fully_answered:
            log.info("The list does not have the detail the customer asked for, asking the pharmacist")
            return self._escalate(chat_id, text, answer.summary, False, replace_after=before)
        if answer.kind == "answer" and not self._is_grounded(chat_id, answer, result["messages"]):
            log.warning("Answer without real sources %s, asking the pharmacist", answer.sources)
            return self._escalate(chat_id, text, "", False, replace_after=before)
        if answer.kind == "answer":
            return Reply(answer.kind, answer.reply.strip() + self._warnings(chat_id, answer.sources))
        return Reply(answer.kind, answer.reply.strip())

    def group_pending(self) -> None:
        """Put new waiting questions together with others that ask the same thing.

        A question joins a group once and stays there, so a number the pharmacist has already
        seen keeps its meaning.
        """
        pending = self.questions.pending()
        new = [q for q in pending if q.group_id is None]
        if not new:
            return
        for question in new:
            if question.sensitive:  # personal, so it always gets its own answer
                self.questions.set_group(question.id, question.id)

        new_ids = {q.id for q in new if not q.sensitive}
        # Each existing group is represented by one question, under the group's number.
        old = {q.number: q for q in pending if q.group_id is not None and not q.sensitive}
        listed = [(number, q.topic or q.text, q.context) for number, q in old.items()]
        listed += [(q.id, q.text, q.context) for q in new if q.id in new_ids]

        groups = []
        if new_ids and len(listed) > 1:
            lines = [
                json.dumps({"id": i, "question": text, "conversation_before": before}, ensure_ascii=False)
                for i, text, before in listed
            ]
            try:
                groups = self._grouping_chain.invoke({"questions": "\n".join(lines)}).groups
            except Exception:
                log.exception("Could not combine repeated questions, so they are shown separately")
                return  # tried again next time

        for group in groups:
            joining = sorted(new_ids & set(group.ids))
            existing = sorted(old.keys() & set(group.ids))
            if not joining or len(joining) + len(existing) < 2:
                continue
            number = existing[0] if existing else joining[0]
            for question_id in [number, *joining]:
                self.questions.set_group(question_id, number, group.topic.strip())
            new_ids -= set(joining)
        for question_id in new_ids:
            self.questions.set_group(question_id, question_id)

    def remember_answer(self, question: Question, answer: str) -> None:
        """Add the pharmacist's answer to that customer's conversation memory."""
        self._remember(
            question.chat_id,
            f"ما رد الصيدلي على سؤالي: {question.text}",
            AgentReply(kind="answer", reply=f"رد الصيدلي: {answer}", sources=[f"A{question.number}"]),
        )

    def save_for_reuse(self, group: list[Question], answer: str) -> bool:
        """Save the answer for future customers, if it suits everyone. True if saved."""
        if any(question.sensitive for question in group):
            return False
        first = group[0]
        try:
            decision = self._reuse_chain.invoke(
                {"context": first.context or "-", "question": first.topic or first.text, "answer": answer}
            )
        except Exception:
            log.exception("Could not decide on reuse, so the answer is not saved")
            return False
        # Check the rewritten question too: it may reveal a sensitive topic from the context.
        if not decision.reusable or is_sensitive(f"{decision.question} {answer}"):
            return False
        self._kb.save_answer(first.number, decision.question, answer)
        return True

    def remove_saved_answer(self, question_id: int) -> bool:
        return self._kb.remove_answer(question_id)

    def forget(self, chat_id: int) -> None:
        self._checkpointer.delete_thread(str(chat_id))
        self._warned.pop(chat_id, None)

    # --- helpers ---

    def _warnings(self, chat_id: int, sources: list[str]) -> str:
        """The products' warnings, word for word from the list, so they never depend on the model.

        Not repeated while the customer keeps asking about the same product.
        """
        shown = self._warned.get(chat_id, set())
        warnings = self._kb.warnings(sources)
        self._warned[chat_id] = {product_id for product_id, _, _ in warnings}
        new = [(name, text) for product_id, name, text in warnings if product_id not in shown]
        if not new:
            return ""
        if len(warnings) == 1:
            return f"\n\n⚠️ تحذير: {new[0][1]}"
        return "\n\n⚠️ تحذيرات:\n" + "\n".join(f"• {name}: {text}" for name, text in new)

    def _escalate(
        self,
        chat_id: int,
        text: str,
        summary: str,
        sensitive: bool,
        message: str = WAITING,
        replace_after: list[AnyMessage] | None = None,
    ) -> Reply:
        if replace_after is not None:
            # Drop the model's unsent draft, so memory holds what the customer really saw.
            self._undo(chat_id, replace_after)
        context = _last_exchange(self._messages(chat_id))
        question_id = self.questions.add(chat_id, text, summary, context, sensitive)
        self._remember(chat_id, text, AgentReply(kind="ask_pharmacist", reply=message))
        return Reply("ask_pharmacist", message, question_id)

    def _parse(self, message: AnyMessage) -> AgentReply | None:
        try:
            return reply_parser.parse(message.text)
        except OutputParserException:
            pass
        try:
            return self._repair_chain.invoke({"text": message.text})
        except OutputParserException:
            return None

    def _is_grounded(self, chat_id: int, answer: AgentReply, messages: list[AnyMessage]) -> bool:
        """An answer must name sources, and each must be something the search really returned."""
        known = {f"A{i}" for i in self.questions.answered_numbers(chat_id)}
        for message in messages:
            if isinstance(message, ToolMessage):
                known.update(message.artifact or [])
        return bool(answer.sources) and set(answer.sources) <= known

    def _config(self, chat_id: int) -> dict:
        return {"configurable": {"thread_id": str(chat_id)}}

    def _messages(self, chat_id: int) -> list[AnyMessage]:
        return self._agent.get_state(self._config(chat_id)).values.get("messages", [])

    def _remember(self, chat_id: int, customer: str, reply: AgentReply) -> None:
        # Stored as JSON, like the model's own replies, so it keeps answering in that format.
        messages = [HumanMessage(customer), AIMessage(reply.model_dump_json())]
        self._agent.update_state(self._config(chat_id), {"messages": messages}, as_node="model")

    def _undo(self, chat_id: int, before: list[AnyMessage]) -> None:
        keep = {message.id for message in before}
        extra = [RemoveMessage(m.id) for m in self._messages(chat_id) if m.id not in keep]
        if extra:
            self._agent.update_state(self._config(chat_id), {"messages": extra}, as_node="model")


def _last_exchange(messages: list[AnyMessage]) -> str:
    """The previous customer message and reply, for the pharmacist to read."""
    lines: list[str] = []
    for message in reversed(messages):
        if isinstance(message, AIMessage) and not message.tool_calls and not lines:
            try:
                lines.append(f"المساعد: {reply_parser.parse(message.text).reply}")
            except OutputParserException:
                lines.append(f"المساعد: {message.text}")
        elif isinstance(message, HumanMessage):
            lines.append(f"العميل: {message.text}")
            break
    return "\n".join(reversed(lines))[:600]


def build_assistant(settings: Settings) -> Assistant:
    """Connect all the parts, using the real model and files."""
    settings.storage_dir.mkdir(exist_ok=True)
    products = load_products(settings.products_file)
    routines = load_routines(settings.routines_file) if settings.routines_file else []
    kb = KnowledgeBase(load_embeddings(settings.embedding_model), settings.storage_dir, settings.currency)
    rebuilt = kb.index_products(products, settings.embedding_model, routines)
    log.info(
        "%d products and %d instructions ready (%s)",
        len(products),
        len(routines),
        "indexed now" if rebuilt else "no changes",
    )

    memory = SqliteSaver(sqlite3.connect(settings.storage_dir / "memory.db", check_same_thread=False))
    if rebuilt:
        # Old chats may hold old prices and products, so every chat starts again.
        memory.setup()
        with memory.cursor() as cursor:
            cursor.execute("DELETE FROM checkpoints")
            cursor.execute("DELETE FROM writes")
    return Assistant(
        model=init_chat_model(settings.llm_model, timeout=60, max_retries=3),
        kb=kb,
        questions=QuestionStore(settings.storage_dir / "questions.db"),
        checkpointer=memory,
    )
