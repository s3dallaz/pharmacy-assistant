"""The agent with a scripted fake model: checks our logic without internet or a key."""

import json

import pytest
from langchain_core.documents import Document
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langgraph.checkpoint.memory import InMemorySaver

from pharmacy_bot.assistant import MEMORY_MESSAGES, URGENT, WAITING, Assistant, AssistantUnavailable
from pharmacy_bot.questions import QuestionStore
from pharmacy_bot.safety import is_sensitive, is_urgent


class ScriptedModel(BaseChatModel):
    script: list = []
    seen: list = []

    @property
    def _llm_type(self):
        return "scripted"

    def bind_tools(self, tools, **kwargs):
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        self.seen.append(messages)
        step = self.script.pop(0)
        if isinstance(step, Exception):
            raise step
        return ChatResult(generations=[ChatGeneration(message=step)])


class FakeKB:
    def __init__(self):
        self.saved = {}

    def search(self, query, max_price=None):
        return [Document("المنتج: شامبو صافي", metadata={"id": "P2"})]

    def product_names(self):
        return ["شامبو صافي"]

    def warnings(self, ids):
        known = {"P2": ("شامبو صافي", "لا يستخدم على جرح."), "P3": ("زيت", "يحتوي على مكسرات.")}
        return [(i, *known[i]) for i in ids if i in known]

    def save_answer(self, question_id, question, answer):
        self.saved[question_id] = (question, answer)


def search(query="قشرة"):
    return AIMessage("", tool_calls=[{"name": "search_products", "args": {"query": query}, "id": "c1"}])


def say(kind, reply="رد", sources=(), summary=""):
    body = {"kind": kind, "reply": reply, "sources": list(sources), "summary": summary}
    return AIMessage(f"```json\n{json.dumps(body, ensure_ascii=False)}\n```")


def grouping(*groups):
    return AIMessage(json.dumps({"groups": [{"ids": ids, "topic": topic} for ids, topic in groups]}))


def reuse(reusable, question="هل يوجد توصيل؟"):
    return AIMessage(json.dumps({"reusable": reusable, "question": question}))


@pytest.fixture
def make():
    def build(*script):
        model = ScriptedModel(script=list(script), seen=[])
        assistant = Assistant(model, FakeKB(), QuestionStore(":memory:"), InMemorySaver())
        return assistant, model

    return build


def test_answers_from_search(make):
    bot, _ = make(search(), say("answer", "جرب شامبو صافي", ["P2"]))
    result = bot.reply(1, "عندي قشرة")
    assert (result.kind, result.text) == ("answer", "جرب شامبو صافي\n\n⚠️ تحذير: لا يستخدم على جرح.")
    assert bot.questions.pending() == []


def test_missing_detail_goes_to_the_pharmacist(make):
    """The small model likes to reply "ask the pharmacist" instead of passing the question on."""
    body = {"kind": "answer", "fully_answered": False, "reply": "اسأل الصيدلي", "sources": ["P2"]}
    bot, _ = make(search(), AIMessage(json.dumps(body, ensure_ascii=False)))
    assert bot.reply(1, "فيه ايه الشامبو؟").text == WAITING
    assert len(bot.questions.pending()) == 1


@pytest.mark.parametrize("sources", [["P99"], []])
def test_answer_without_real_source_goes_to_pharmacist(make, sources):
    bot, _ = make(search(), say("answer", "منتج خيالي", sources))
    result = bot.reply(1, "عندي قشرة")
    assert result.text == WAITING
    assert len(bot.questions.pending()) == 1
    assert "منتج خيالي" not in str(bot._messages(1))


def test_warnings_are_added_once_per_topic(make):
    bot, _ = make(
        search(), say("answer", "أ", ["P2"]), say("answer", "ب", ["P2"]),
        say("answer", "ج", ["P2", "P3"]), say("answer", "د", ["P3"]), say("answer", "ه", ["P2"]), say("chat", "و"),
        say("answer", "ز", ["P2"]),
    )
    # P3 also counts as found, as if a second search had returned it.
    bot._is_grounded = lambda *args: True
    texts = [bot.reply(1, "سؤال").text for _ in range(6)]
    assert texts == [
        "أ\n\n⚠️ تحذير: لا يستخدم على جرح.",
        "ب",  # still the same product
        "ج\n\n⚠️ تحذيرات:\n• زيت: يحتوي على مكسرات.",  # only the new one, by name
        "د",
        "ه\n\n⚠️ تحذير: لا يستخدم على جرح.",  # back to it later: shown again
        "و",
    ]
    bot.forget(1)
    assert "⚠️" in bot.reply(1, "سؤال").text


def test_follow_up_uses_memory_and_customers_are_separate(make):
    bot, model = make(search(), say("answer", "شامبو صافي", ["P2"]), say("answer", "145", ["P2"]), say("chat"))
    bot.reply(1, "عندي قشرة")
    assert bot.reply(1, "بكام؟").text == "145"
    assert "عندي قشرة" in str(model.seen[2])
    bot.reply(2, "اهلا")
    assert "عندي قشرة" not in str(model.seen[3])


def test_sensitive_case_skips_the_model_and_keeps_context(make):
    bot, model = make(search(), say("answer", "جرب شامبو صافي", ["P2"]))
    bot.reply(1, "عندي قشرة")
    result = bot.reply(1, "ينفع وانا حامل؟")
    assert result.text == WAITING
    assert len(model.seen) == 2
    [question] = bot.questions.pending()
    assert question.sensitive
    assert question.context == "العميل: عندي قشرة\nالمساعد: جرب شامبو صافي"


def test_urgent_case_sends_to_emergency(make):
    bot, _ = make()
    assert bot.reply(1, "حطيت الكريم وعندي ضيق في التنفس").text == URGENT
    assert len(bot.questions.pending()) == 1


def test_model_can_ask_the_pharmacist(make):
    bot, _ = make(search(), say("ask_pharmacist", "x", summary="يسأل عن التوصيل"))
    assert bot.reply(1, "عندكم توصيل؟").text == WAITING
    assert bot.questions.pending()[0].summary == "يسأل عن التوصيل"


def test_plain_text_output_is_repaired(make):
    bot, _ = make(AIMessage("اهلا بيك"), say("chat", "اهلا بيك"))
    assert bot.reply(1, "سلام").text == "اهلا بيك"


def test_unreadable_output_goes_to_pharmacist(make):
    bot, _ = make(AIMessage("???"), AIMessage("???"))
    assert bot.reply(1, "سؤال").text == WAITING


def test_endless_searching_stops(make):
    bot, model = make(*[search() for _ in range(4)], AIMessage("???"))
    assert bot.reply(1, "سؤال").text == WAITING
    assert len(model.seen) == 5  # 4 agent calls + 1 repair


def test_model_failure_leaves_memory_clean(make):
    bot, _ = make(say("chat"), search(), ConnectionError("down"), say("chat", "تمام"))
    bot.reply(1, "اهلا")
    before = bot._messages(1)
    with pytest.raises(AssistantUnavailable):
        bot.reply(1, "عندي قشرة")
    assert bot._messages(1) == before
    assert bot.questions.pending() == []
    assert bot.reply(1, "مرة تانية").text == "تمام"


def test_pharmacist_answer_is_remembered_and_reused(make):
    bot, model = make(search(), say("ask_pharmacist"), reuse(True), say("answer", "ايوه", ["A1"]))
    question = bot.questions.get(bot.reply(1, "عندكم توصيل؟").question_id)
    assert bot.questions.claim(question.id, "نعم")
    bot.remember_answer(question, "نعم")
    assert bot.save_for_reuse([question], "نعم") is True
    assert bot._kb.saved == {1: ("هل يوجد توصيل؟", "نعم")}
    # A follow-up may rely on that answer.
    assert bot.reply(1, "يعني فيه توصيل؟").text == "ايوه"
    assert "رد الصيدلي: نعم" in str(model.seen[-1])


@pytest.mark.parametrize("decision", [reuse(False), reuse(True, "هل يناسب الحامل؟"), ConnectionError()])
def test_personal_answers_are_not_saved(make, decision):
    bot, _ = make(search(), say("ask_pharmacist"), decision)
    question = bot.questions.get(bot.reply(1, "ينفع ليا؟").question_id)
    assert bot.save_for_reuse([question], "نعم") is False
    assert bot._kb.saved == {}


def test_sensitive_answers_are_never_saved(make):
    bot, model = make()
    question = bot.questions.get(bot.reply(1, "عندي حساسية من اللوز").question_id)
    assert bot.save_for_reuse([question], "تجنب الزيت") is False
    assert model.seen == []


def test_long_chats_send_only_recent_messages(make):
    bot, model = make(*[say("chat") for _ in range(20)])
    for i in range(20):
        bot.reply(1, f"رسالة {i}")
    assert len(model.seen[-1]) <= MEMORY_MESSAGES + 1  # + system prompt
    assert "رسالة 19" in str(model.seen[-1])


def test_forget(make):
    bot, _ = make(say("chat"))
    bot.reply(1, "اهلا")
    bot.forget(1)
    assert bot._messages(1) == []


def test_question_can_only_be_answered_once():
    store = QuestionStore(":memory:")
    number = store.add(1, "س", "", "", False)
    assert [q.id for q in store.claim(number, "ج")] == [number]
    assert store.claim(number, "ج2") == []
    assert store.get(number).answer == "ج"


def ask_directly(bot, *texts, sensitive=False):
    return [bot.questions.add(i, text, "", "", sensitive) for i, text in enumerate(texts, start=1)]


def shown(bot):
    return [[q.id for q in group] for group in bot.questions.pending_groups()]


def test_repeated_questions_are_combined_and_numbers_stay_stable(make):
    bot, model = make(
        grouping(([1, 3], "هل يوجد توصيل؟")),
        grouping(([1, 4], "هل تتوفر خدمة توصيل؟")),
    )
    ask_directly(bot, "عندكم توصيل؟", "مواعيدكم ايه؟", "بتوصلوا للبيت؟")
    bot.group_pending()
    assert shown(bot) == [[1, 3], [2]]
    bot.group_pending()  # nothing new, so the model is not called
    assert len(model.seen) == 1

    ask_directly(bot, "في توصيل؟")
    bot.group_pending()
    assert shown(bot) == [[1, 3, 4], [2]]
    assert {q.topic for q in bot.questions.pending_groups()[0]} == {"هل تتوفر خدمة توصيل؟"}
    assert [q.id for q in bot.questions.claim(1, "نعم")] == [1, 3, 4]


def test_sensitive_questions_are_never_combined(make):
    bot, model = make()
    ask_directly(bot, "انا حامل ينفع الريتينول؟", "حامل وعايزة ريتينول", sensitive=True)
    ask_directly(bot, "عندكم توصيل؟")
    bot.group_pending()
    assert shown(bot) == [[1], [2], [3]]
    assert model.seen == []


def test_wrong_ids_from_the_model_are_ignored(make):
    bot, _ = make(grouping(([1, 99], "x"), ([2], "y"), ([2, 3], "z"), ([3, 1], "again")))
    ask_directly(bot, "أ", "ب", "ج")
    bot.questions.add(9, "عندي حساسية", "", "", True)
    bot.group_pending()
    assert shown(bot) == [[1], [2, 3], [4]]


def test_two_shown_questions_are_not_merged_later(make):
    bot, _ = make(grouping(), grouping(([1, 2, 3], "x")))
    ask_directly(bot, "أ", "ب")
    bot.group_pending()
    ask_directly(bot, "ج")
    bot.group_pending()
    assert shown(bot) == [[1, 3], [2]]


def test_failed_grouping_shows_questions_separately_and_tries_again(make):
    bot, _ = make(ConnectionError("down"), grouping(([1, 2], "x")))
    ask_directly(bot, "أ", "ب")
    bot.group_pending()
    assert shown(bot) == [[1], [2]]
    bot.group_pending()
    assert shown(bot) == [[1, 2]]


def test_old_question_file_is_updated_without_losing_questions(tmp_path):
    import sqlite3

    db = sqlite3.connect(tmp_path / "q.db")
    db.execute(
        "CREATE TABLE questions (id INTEGER PRIMARY KEY AUTOINCREMENT, chat_id INTEGER NOT NULL, text TEXT NOT NULL,"
        " summary TEXT NOT NULL, context TEXT NOT NULL, sensitive INTEGER NOT NULL,"
        " status TEXT NOT NULL DEFAULT 'pending', answer TEXT, created_at TEXT)"
    )
    db.execute("INSERT INTO questions (chat_id, text, summary, context, sensitive) VALUES (5, 'قديم', '', '', 0)")
    db.commit()
    db.close()
    for _ in range(2):  # opening it again is fine too
        store = QuestionStore(tmp_path / "q.db")
        assert [(q.text, q.number) for q in store.pending()] == [("قديم", 1)]
        store.close()


@pytest.mark.parametrize(
    "text",
    ["أنا حامل ينفع الريتينول", "مناسب للحامل؟", "وبرضع ابني", "عندي حَسَاسِيَّة من اللوز", "عندي إكزيما",
     "عندي الصدفية", "كريم لطفل رضيع", "باخد روكتان", "ينفع في الحمل؟", "أثناء الرضاعة"],
)
def test_sensitive_words(text):
    assert is_sensitive(text)


@pytest.mark.parametrize(
    "text",
    ["غسول للبشرة الحساسة", "بشرتي حساسة", "شعري مش متحمل الصبغة", "كريم يتحمل الماء", "عندي قشرة", "بكام الشامبو"],
)
def test_ordinary_words_are_not_sensitive(text):
    assert not is_sensitive(text)


@pytest.mark.parametrize("text", ["مش قادر اتنفس", "عندي ضيق تنفس", "وشي ورم بعد الكريم", "تورم في الوجه"])
def test_urgent_words(text):
    assert is_urgent(text)


@pytest.mark.parametrize("text", ["عايز شامبو", "انتفاخ تحت العين", "كريم لتنفس البشرة"])
def test_ordinary_words_are_not_urgent(text):
    assert not is_urgent(text)
