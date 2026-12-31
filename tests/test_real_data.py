"""The pharmacy's own files, and the instructions for using products together."""

import pytest
from openpyxl import load_workbook

from pharmacy_bot.assistant import make_search_tool
from pharmacy_bot.catalog import CatalogError, load_products
from pharmacy_bot.config import ROOT
from pharmacy_bot.routines import load_routines
from pharmacy_bot.safety import is_sensitive
from pharmacy_bot.search import KnowledgeBase, load_embeddings

MODEL = "intfloat/multilingual-e5-small"
PRODUCTS = ROOT / "data" / "products.xlsx"
ROUTINES = ROOT / "data" / "routines.xlsx"
# The pharmacy's files are not uploaded to GitHub, so a downloaded copy skips the tests that read them.
needs_real_files = pytest.mark.skipif(
    not (PRODUCTS.exists() and ROUTINES.exists()), reason="the pharmacy's own files are not here"
)


@pytest.fixture(scope="module")
def kb(tmp_path_factory):
    if not (PRODUCTS.exists() and ROUTINES.exists()):
        pytest.skip("the pharmacy's own files are not here")
    kb = KnowledgeBase(load_embeddings(MODEL), tmp_path_factory.mktemp("kb"), "جنيه")
    kb.index_products(load_products(PRODUCTS), MODEL, load_routines(ROUTINES))
    return kb


def names(kb, question):
    return [doc.metadata.get("name", "") for doc in kb.search(question)]


@needs_real_files
def test_every_product_has_a_price_and_its_own_name():
    products = load_products(PRODUCTS)
    assert len({p.name for p in products}) == len(products)
    assert all(p.price for p in products)


@needs_real_files
def test_notes_for_the_pharmacist_never_reach_the_model():
    notes = [row[4] for row in load_workbook(ROUTINES).active.iter_rows(min_row=2, values_only=True) if row[4]]
    assert notes
    texts = " ".join(r.to_text() for r in load_routines(ROUTINES))
    assert not any(note in texts for note in notes)
    assert not any(word in texts for word in ("عضل", "زبادي", "عدات"))


@pytest.mark.parametrize(
    "question, expected",
    [
        ("عندي قشرة في شعري", "شامبو القشرة 200 مل"),
        ("عندي صلع وراثي", "سبراي الإنبات للصلع الوراثي"),
        ("عندي سواد تحت عيني", "رول أون هالات العين"),
        ("عندي عين سمكة في رجلي", "مس السنط والكالو وعين السمكة (بديل الجراحة)"),
        ("تنت للخدود", "حمرة (تنت)"),
        ("شامبو لابني الصغير", "شامبو الأطفال بلا دموع 200 مل"),
        ("ازاي استخدم التقشير البارد مع السيروم والغسول", "التقشير البارد والسيروم والغسول"),
        ("ازاي استخدم التقشير البارد مع الكريم", "التقشير البارد والكريم"),
        ("طريقة استخدام شامبو القشرة وسيروم الانبات", "شامبو القشرة وسبراي القشرة وسيروم الإنبات"),
        ("ازاي استخدم لوشن المناطق الحساسة", "تفتيح المناطق الحساسة"),
        ("الصابون المغربي بيتعمل ازاي", "الصابون المغربي والكريم"),
    ],
)
def test_question_finds_the_right_text(kb, question, expected):
    assert expected in names(kb, question)


def test_the_model_sees_the_product_names(kb):
    """So it can turn "كعبي خشن" into the list's own words."""
    assert "كالس أوف لتنعيم القدم" in make_search_tool(kb).description


def test_instruction_warnings_are_added_by_the_code(kb):
    [(_, title, warning)] = kb.warnings(["R5"])
    assert title == "التقشير البارد والكريم" and "ممنوع الصابونة قبل التقشير" in warning


def test_bad_instructions_file_says_what_is_wrong(tmp_path):
    path = tmp_path / "r.csv"
    path.write_text("العنوان,المنتجات\nا,ب\n", encoding="utf-8")
    with pytest.raises(CatalogError, match="الخطوات"):
        load_routines(path)


@pytest.mark.parametrize("text", ["بكام كريم الإكزيمة", "آخد حقن فيتامين د ازاي", "الأقراص قبل الأكل؟", "فيتامين دال"])
def test_medicine_questions_go_to_the_pharmacist(text):
    assert is_sensitive(text)


@pytest.mark.parametrize("text", ["بكام كريم الحبوب", "سيروم فيتامين سي", "عندي حبوب في وشي"])
def test_acne_and_skin_care_do_not(text):
    assert not is_sensitive(text)
