"""Generates a small, deterministic store-sales dataset (Q1 2025, 3 stores).

Two patterns are planted on purpose so the analysis tool has something real to find:
  - Beverages dip by ~30% in February
  - Store 103 grows month on month
"""
import random
from datetime import date, timedelta
from pathlib import Path

import pandas as pd

DATA_PATH = Path(__file__).parent / "data" / "sales.csv"

PRODUCTS = {  # sku: (category, list price)
    "BEV-COLA": ("Beverages", 1.20), "BEV-WATER": ("Beverages", 0.80), "BEV-JUICE": ("Beverages", 2.50),
    "SNK-CRISPS": ("Snacks", 1.00), "SNK-CHOC": ("Snacks", 1.50), "SNK-NUTS": ("Snacks", 3.00),
    "DAI-MILK": ("Dairy", 1.10), "DAI-CHEESE": ("Dairy", 3.50), "DAI-YOGHURT": ("Dairy", 0.90),
    "BAK-BREAD": ("Bakery", 1.40), "BAK-CROISSANT": ("Bakery", 0.95), "BAK-CAKE": ("Bakery", 4.00),
}
STORES = [101, 102, 103]


def make(path: Path = DATA_PATH, seed: int = 42) -> Path:
    rng = random.Random(seed)
    rows = []
    d = date(2025, 1, 1)
    while d <= date(2025, 3, 31):
        for store in STORES:
            for sku in rng.sample(list(PRODUCTS), k=rng.randint(4, 8)):
                category, price = PRODUCTS[sku]
                on_promo = rng.random() < 0.25
                units = rng.randint(1, 20)
                if on_promo:
                    units = int(units * 1.6) + 1
                if category == "Beverages" and d.month == 2:
                    units = max(1, int(units * 0.7))
                if store == 103:
                    units = int(units * (1 + 0.15 * (d.month - 1))) or 1
                unit_price = round(price * (0.8 if on_promo else 1.0), 2)
                rows.append({
                    "date": d, "store_id": store, "sku": sku, "category": category,
                    "units_sold": units, "unit_price": unit_price, "on_promo": on_promo,
                    "revenue": round(units * unit_price, 2),
                })
        d += timedelta(days=1)

    df = pd.DataFrame(rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return path


if __name__ == "__main__":
    print(f"Wrote {make()}")
