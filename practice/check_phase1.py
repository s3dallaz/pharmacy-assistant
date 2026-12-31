"""Checks the phase 1 exercise. Run with: python -m practice.check_phase1"""

from pathlib import Path

from pharmacy_bot.catalog import COLUMN_NAMES, Product, load_products


def main() -> None:
    if "brand" not in COLUMN_NAMES:
        print("Step 1 is missing: add \"brand\" to COLUMN_NAMES")
        return
    if "brand" not in Product.__dataclass_fields__:
        print("Step 2 is missing: add a brand field to Product")
        return
    shampoo, cream = load_products(Path(__file__).parent / "products_with_brand.csv")
    if shampoo.brand != "نضارة":
        print("Step 4 is missing: read the brand in load_products")
        return
    if "الماركة: نضارة" not in shampoo.to_text("جنيه"):
        print("Step 3 is missing: add the line (\"الماركة\", self.brand) in to_text")
        return
    if "الماركة" in cream.to_text("جنيه"):
        print("Almost: a product without a brand should not show the word الماركة")
        return
    print("Well done, all 4 steps work! This is the text the AI would read:\n")
    print(shampoo.to_text("جنيه"))


if __name__ == "__main__":
    main()
