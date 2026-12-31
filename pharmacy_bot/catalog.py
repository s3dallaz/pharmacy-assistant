"""Phase 1: read the pharmacy's product list (.csv or .xlsx) into Product objects."""

import csv
import re
from dataclasses import dataclass
from pathlib import Path

from openpyxl import load_workbook

# The pharmacy's file may use English or Arabic column titles.
COLUMN_NAMES = {
    "name": ["name", "product", "product name", "الاسم", "اسم المنتج", "المنتج"],
    "description": ["description", "details", "الوصف", "وصف المنتج", "التفاصيل"],
    "category": ["category", "type", "الفئة", "القسم", "النوع", "التصنيف"],
    "brand": ["brand", "الماركة"],
    "price": ["price", "السعر", "سعر"],
    "ingredients": ["ingredients", "المكونات", "التركيب"],
    "usage": ["usage", "how to use", "الاستخدام", "طريقة الاستخدام"],
    "warnings": ["warnings", "التحذيرات", "تحذيرات", "موانع الاستخدام"],
    "in_stock": ["in_stock", "in stock", "stock", "متوفر", "التوفر"],
}
NO_WORDS = {"no", "false", "0", "لا", "غير متوفر", "out of stock"}
ARABIC_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩٫", "0123456789.", "٬,")


class CatalogError(ValueError):
    """The product file cannot be used. The message says what to fix."""


@dataclass(frozen=True)
class Product:
    id: str
    name: str
    description: str
    category: str = ""
    price: float | None = None
    ingredients: str = ""
    usage: str = ""
    warnings: str = ""
    in_stock: bool | None = None  # None = the list does not say

    def to_text(self, currency: str) -> str:
        """The text that is searched, and that the model reads."""
        # Two clearly different phrases: with "متوفر / غير متوفر" the model once mixed them up.
        stock = {True: "موجود", False: "نفد من المخزون ولا يمكن شراؤه الآن", None: ""}[self.in_stock]
        price = f"{self.price:g} {currency}" if self.price is not None else ""
        fields = [
            ("المنتج", self.name),
            ("الفئة", self.category),
            ("الوصف", self.description),
            ("المكونات", self.ingredients),
            ("طريقة الاستخدام", self.usage),
            ("تحذيرات", self.warnings),
            ("السعر", price),
            ("حالة المخزون", stock),
        ]
        return "\n".join(f"{label}: {value}" for label, value in fields if value)


def load_products(path: Path) -> list[Product]:
    if not path.exists():
        raise CatalogError(f"Product file not found: {path}")
    rows = _read_rows(path)
    if not rows:
        raise CatalogError(f"Product file is empty: {path}")

    columns = _match_columns(rows[0])
    for required in ("name", "description"):
        if required not in columns:
            raise CatalogError(
                f"Column '{required}' not found in {path.name}. Columns there: {rows[0]}. "
                f"Accepted titles: {COLUMN_NAMES[required]}"
            )

    products = []
    for line, row in enumerate(rows[1:], start=2):
        cell = {f: row[i].strip() if i < len(row) else "" for f, i in columns.items()}
        if not any(cell.values()):
            continue
        if not cell["name"]:
            raise CatalogError(f"{path.name}, row {line}: the product has no name")
        products.append(
            Product(
                id=f"P{len(products) + 1}",
                name=cell["name"],
                description=cell["description"],
                category=cell.get("category", ""),
                price=_parse_price(cell.get("price", "")),
                ingredients=cell.get("ingredients", ""),
                usage=cell.get("usage", ""),
                warnings=cell.get("warnings", ""),
                in_stock=_parse_stock(cell.get("in_stock", "")),
            )
        )
    if not products:
        raise CatalogError(f"No products found in {path.name}")
    return products


def _read_rows(path: Path) -> list[list[str]]:
    if path.suffix.lower() == ".csv":
        with path.open(encoding="utf-8-sig", newline="") as file:
            return list(csv.reader(file))
    if path.suffix.lower() == ".xlsx":
        workbook = load_workbook(path, read_only=True, data_only=True)
        rows = [
            ["" if value is None else str(value) for value in row]
            for row in workbook.active.iter_rows(values_only=True)
        ]
        workbook.close()
        return rows
    raise CatalogError(f"Use a .csv or .xlsx product file, not '{path.suffix}'")


def _match_columns(header: list[str]) -> dict[str, int]:
    titles = [title.strip().lower() for title in header]
    return {
        field: titles.index(name)
        for field, names in COLUMN_NAMES.items()
        for name in names
        if name in titles
    }


def _parse_price(text: str) -> float | None:
    match = re.search(r"\d+(\.\d+)?", text.translate(ARABIC_DIGITS))
    return float(match.group()) if match else None


def _parse_stock(text: str) -> bool | None:
    return None if not text else text.lower() not in NO_WORDS
