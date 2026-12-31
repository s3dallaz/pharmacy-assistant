import pytest
from openpyxl import Workbook

from pharmacy_bot.catalog import CatalogError, load_products
from pharmacy_bot.config import ROOT


def test_sample_file_loads():
    products = load_products(ROOT / "data" / "products_sample.csv")
    assert len(products) == 16
    assert products[0].id == "P1"
    assert products[0].price == 120
    assert products[0].in_stock is True
    assert products[4].in_stock is False
    assert "السعر: 120 جنيه" in products[0].to_text("جنيه")
    # Every row must have all its columns (catches a stray comma).
    assert all(p.usage and p.warnings and p.in_stock is not None for p in products)


def test_excel_with_arabic_titles_and_missing_columns(tmp_path):
    book = Workbook()
    book.active.append(["اسم المنتج", "الوصف", "السعر"])
    book.active.append(["كريم", "مرطب", "١٬٢٥٠٫٥ جنيه"])
    book.active.append([None, None, None])
    book.active.append(["جل", "خفيف", None])
    book.save(tmp_path / "p.xlsx")

    cream, gel = load_products(tmp_path / "p.xlsx")
    assert cream.price == 1250.5
    assert cream.in_stock is None
    assert "المخزون" not in cream.to_text("جنيه")
    assert gel.price is None


@pytest.mark.parametrize(
    "content, message",
    [("name,price\nx,1\n", "description"), ("name,description\n,y\n", "row 2"), ("name,description\n", "No products")],
)
def test_bad_files_say_what_is_wrong(tmp_path, content, message):
    path = tmp_path / "p.csv"
    path.write_text(content, encoding="utf-8")
    with pytest.raises(CatalogError, match=message):
        load_products(path)
