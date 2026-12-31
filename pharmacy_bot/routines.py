"""The pharmacist's instructions for using several products together (.csv or .xlsx).

They are kept apart from the products, because the same product is used differently in each set.
"""

from dataclasses import dataclass
from pathlib import Path

from .catalog import CatalogError, _read_rows

# Any other column is ignored, so the file can also hold notes that customers must not get.
TITLES = {"title": "العنوان", "products": "المنتجات", "steps": "الخطوات", "warnings": "التحذيرات"}


@dataclass(frozen=True)
class Routine:
    id: str
    title: str
    products: str
    steps: str
    warnings: str = ""

    def to_text(self) -> str:
        text = f"طريقة استخدام: {self.title}\nالمنتجات معا: {self.products}\nالخطوات:\n{self.steps}"
        return f"{text}\nتحذيرات: {self.warnings}" if self.warnings else text


def load_routines(path: Path) -> list[Routine]:
    if not path.exists():
        raise CatalogError(f"Instructions file not found: {path}")
    header, *rows = _read_rows(path) or [[]]
    header = [title.strip() for title in header]
    for title in TITLES.values():
        if title not in header:
            raise CatalogError(f"Column '{title}' not found in {path.name}. Columns there: {header}")

    routines = []
    for line, row in enumerate(rows, start=2):
        if not any(cell.strip() for cell in row):
            continue
        row = row + [""] * (len(header) - len(row))
        cell = {field: row[header.index(title)].strip() for field, title in TITLES.items()}
        if not cell["title"] or not cell["steps"]:
            raise CatalogError(f"{path.name}, row {line}: a title and steps are needed")
        routines.append(Routine(id=f"R{len(routines) + 1}", **cell))
    return routines
