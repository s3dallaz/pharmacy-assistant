"""All real parts together (files, search, memory on disk); only the language model is scripted."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from functools import lru_cache

import pytest

import pharmacy_bot.assistant as assistant_module
from pharmacy_bot.assistant import AssistantUnavailable, build_assistant
from pharmacy_bot.config import ROOT, load_settings

from test_assistant import ScriptedModel, reuse, say, search


# The real search model, loaded once instead of at every simulated restart.
load_once = lru_cache(assistant_module.load_embeddings)


@pytest.fixture(autouse=True)
def one_search_model(monkeypatch):
    monkeypatch.setattr(assistant_module, "load_embeddings", load_once)


@pytest.fixture
def settings(tmp_path):
    return replace(
        load_settings(),
        storage_dir=tmp_path,
        products_file=ROOT / "data" / "products_sample.csv",
        routines_file=None,
        llm_model="google_genai:gemini-3.5-flash-lite",
    )


def test_everything_survives_a_restart(settings, monkeypatch):
    model = ScriptedModel(seen=[])
    monkeypatch.setattr(assistant_module, "init_chat_model", lambda *a, **k: model)

    # First run: one answer, and one question that the pharmacist answers.
    model.script = [
        search("قشرة"), say("answer", "شامبو صافي", ["P2"]),
        search("توصيل"), say("ask_pharmacist"), reuse(True, "هل يوجد توصيل للمنازل؟"),
    ]
    bot = build_assistant(settings)
    # The Telegram bot calls it from worker threads, so the test does too.
    with ThreadPoolExecutor(1) as other_thread:
        assert other_thread.submit(bot.reply, 1, "عندي قشرة").result().kind == "answer"
        number = other_thread.submit(bot.reply, 1, "عندكم توصيل؟").result().question_id
        question = bot.questions.get(number)
        bot.questions.claim(number, "نعم داخل المدينة")
        other_thread.submit(bot.remember_answer, question, "نعم داخل المدينة").result()
        assert other_thread.submit(bot.save_for_reuse, [question], "نعم داخل المدينة").result()
    assert "بيريثيون" in str(model.seen[1])  # the model really read the product details

    # Second run: another customer asks the same, and the saved answer is found.
    model.script = [search("بتوصلوا للبيت؟"), say("answer", "ايوه", [f"A{number}"]), say("answer", "145", ["P2"])]
    bot = build_assistant(settings)
    assert bot.reply(2, "بتوصلوا للبيت؟").kind == "answer"
    assert "نعم داخل المدينة" in str(model.seen[-1])
    # The first customer is still remembered. The warning is from the product list.
    assert bot.reply(1, "بكام الشامبو؟").text.startswith("145\n\n⚠️ تحذير: لا يستخدم على فروة رأس مجروحة")
    assert "عندي قشرة" in str(model.seen[-1])


def test_changed_products_start_new_chats(settings, monkeypatch, tmp_path):
    """Otherwise the assistant could repeat an old price from the conversation."""
    model = ScriptedModel(seen=[], script=[search("قشرة"), say("answer", "145", ["P2"])])
    monkeypatch.setattr(assistant_module, "init_chat_model", lambda *a, **k: model)
    build_assistant(settings).reply(1, "عندي قشرة")
    assert build_assistant(settings)._messages(1)  # nothing changed: remembered

    new_list = tmp_path / "new.csv"
    new_list.write_text("name,description,price\nشامبو القشرة,,175\n", encoding="utf-8")
    assert build_assistant(replace(settings, products_file=new_list))._messages(1) == []


def test_real_gemini_client_accepts_our_agent(settings, monkeypatch):
    """No key needed: requests go to a closed local port, so this checks setup and error handling."""
    monkeypatch.setenv("GOOGLE_API_KEY", "not-a-real-key")
    real = assistant_module.init_chat_model
    monkeypatch.setattr(
        assistant_module,
        "init_chat_model",
        lambda name, **k: real(name, **{**k, "max_retries": 1, "base_url": "http://127.0.0.1:9"}),
    )
    bot = build_assistant(settings)
    with pytest.raises(AssistantUnavailable) as error:
        bot.reply(1, "عندي قشرة")
    assert "connect" in repr(error.value.__cause__).lower() or "10061" in repr(error.value.__cause__)
    assert bot._messages(1) == []
