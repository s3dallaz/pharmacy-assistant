"""Uses the real Hugging Face model: this checks that Arabic search actually works."""

import pytest

from pharmacy_bot.catalog import load_products
from pharmacy_bot.config import ROOT
from pharmacy_bot.search import KnowledgeBase, load_embeddings

MODEL = "intfloat/multilingual-e5-small"


@pytest.fixture(scope="module")
def embeddings():
    return load_embeddings(MODEL)


@pytest.fixture(scope="module")
def products():
    return load_products(ROOT / "data" / "products_sample.csv")


@pytest.fixture(scope="module")
def kb(embeddings, products, tmp_path_factory):
    kb = KnowledgeBase(embeddings, tmp_path_factory.mktemp("kb"), "جنيه")
    assert kb.index_products(products, MODEL) is True
    return kb


@pytest.mark.parametrize(
    "question, expected",
    [
        ("عندي قشرة في شعري ايه الحل", "P2"),
        ("شعري مصبوغ وعايز شامبو مناسب", "P3"),
        ("شعري بيقع كتير", "P6"),
        ("بشرتي دهنية وبتلمع", "P8"),
        ("غسول للبشرة الحساسة", "P9"),
        ("عايزة حاجة للبقع الغامقة في وشي", "P12"),
        ("كريم للتجاعيد والخطوط", "P13"),
        ("صن بلوك للوش", "P14"),
        ("شفايفي ناشفة ومشققة", "P15"),
    ],
)
def test_question_finds_the_right_product(kb, question, expected):
    assert expected in [doc.metadata["id"] for doc in kb.search(question)]


def test_warnings_come_from_the_list(kb, products):
    assert kb.warnings(["P1", "A7", "P99"]) == [("P1", products[0].name, products[0].warnings)]


def test_max_price(kb, products):
    price = {p.id: p.price for p in products}
    found = kb.search("شامبو", max_price=130)
    assert found and all(price[doc.metadata["id"]] <= 130 for doc in found)


def test_unchanged_products_are_not_indexed_again(kb, products):
    assert kb.index_products(products, MODEL) is False


def test_saved_answers_are_found_and_can_be_removed(kb):
    kb.save_answer(7, "هل عندكم توصيل للمنازل؟", "نعم، التوصيل متاح داخل المدينة.")
    assert "A7" in [doc.metadata["id"] for doc in kb.search("بتوصلوا للبيت؟")]
    assert kb.remove_answer(7) is True
    assert kb.remove_answer(7) is False
    assert "A7" not in [doc.metadata["id"] for doc in kb.search("بتوصلوا للبيت؟")]


def test_many_customers_at_once_and_a_restart(tmp_path, products):
    """Chroma sometimes broke here ("Nothing found on disk") and stayed broken until a restart."""
    from concurrent.futures import ThreadPoolExecutor

    from langchain_core.embeddings import DeterministicFakeEmbedding

    fake = DeterministicFakeEmbedding(size=32)
    kb = KnowledgeBase(fake, tmp_path, "جنيه")
    kb.index_products(products, "fake")

    def work(i):
        if i % 5 == 0:
            kb.save_answer(i, f"سؤال {i}", "إجابة")
        return len(kb.search(f"بحث {i}")) >= 5

    with ThreadPoolExecutor(8) as pool:
        assert all(pool.map(work, range(400)))

    again = KnowledgeBase(fake, tmp_path, "جنيه")
    assert again.index_products(products, "fake") is False
    assert again.search("سؤال") == kb.search("سؤال")
    assert again.remove_answer(395) and not again.remove_answer(396)
