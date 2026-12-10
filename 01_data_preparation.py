"""
Phase 1: Sample Data Setup & Basic Inventory Exploration (Task 144.1)

This script creates a beginner-friendly sample dataset inspired by WarehouseIQ
(25 distribution centres, multiple product categories, supplier delivery times,
seasonal demand, and current stock levels) and saves it to data/warehouse_inventory.csv.
"""

from pathlib import Path
import numpy as np
import pandas as pd


def generate_warehouse_data(num_rows: int = 1200, seed: int = 42) -> pd.DataFrame:
    """Generate a realistic, beginner-friendly inventory dataset."""
    rng = np.random.default_rng(seed)

    categories = ["Electronics", "Groceries", "Apparel", "Home_Goods", "Health_Care"]
    # Base demand differs by category so models have real patterns to learn
    category_base_demand = {
        "Electronics": 45,
        "Groceries": 95,
        "Apparel": 60,
        "Home_Goods": 35,
        "Health_Care": 55,
    }

    product_ids = [f"PROD_{i:04d}" for i in range(1, num_rows + 1)]
    distribution_centres = [f"DC_{dc:02d}" for dc in rng.integers(1, 26, size=num_rows)]
    chosen_categories = rng.choice(categories, size=num_rows)
    months = rng.integers(1, 13, size=num_rows)
    supplier_delivery_days = rng.integers(2, 22, size=num_rows)
    unit_price = np.round(rng.uniform(5.0, 250.0, size=num_rows), 2)
    promotion_active = rng.choice([0, 1], size=num_rows, p=[0.75, 0.25])

    # Seasonal multiplier: higher demand in Oct-Dec (months 10-12) and summer (5-6)
    seasonal_factor = np.where(
        np.isin(months, [10, 11, 12]),
        1.35,
        np.where(np.isin(months, [5, 6]), 1.15, 0.95),
    )

    base = np.array([category_base_demand[cat] for cat in chosen_categories], dtype=float)
    past_30d_sales = np.maximum(
        2,
        np.round(base * seasonal_factor + promotion_active * 20 + rng.normal(0, 10, size=num_rows)),
    ).astype(int)

    # Next-period actual demand (what our ML models will try to predict)
    noise = rng.normal(0, 5, size=num_rows)
    actual_demand = np.maximum(
        1,
        np.round(
            0.85 * past_30d_sales
            + 12.0 * promotion_active
            + 8.0 * (seasonal_factor - 1.0) * 10
            - 0.4 * supplier_delivery_days
            + noise
        ),
    ).astype(int)

    # Simulate current stock: some products are overstocked, some are understocked
    stock_multiplier = rng.choice([0.4, 1.0, 2.8], size=num_rows, p=[0.25, 0.50, 0.25])
    current_stock = np.maximum(0, np.round(past_30d_sales * stock_multiplier)).astype(int)

    return pd.DataFrame(
        {
            "product_id": product_ids,
            "distribution_centre": distribution_centres,
            "category": chosen_categories,
            "month": months,
            "unit_price": unit_price,
            "promotion_active": promotion_active,
            "supplier_delivery_days": supplier_delivery_days,
            "past_30d_sales": past_30d_sales,
            "current_stock": current_stock,
            "actual_demand": actual_demand,
        }
    )


def main() -> None:
    """Create the dataset and print a simple Phase 1 summary."""
    print("=" * 60)
    print("PHASE 1: WAREHOUSEIQ DATA SETUP & EXPLORATION")
    print("=" * 60)

    data_dir = Path("data")
    data_dir.mkdir(exist_ok=True)
    output_path = data_dir / "warehouse_inventory.csv"

    df = generate_warehouse_data()
    df.to_csv(output_path, index=False)

    low_stock = (df["current_stock"] < df["past_30d_sales"] * 0.6).sum()
    high_stock = (df["current_stock"] > df["past_30d_sales"] * 2.0).sum()

    print(f"Saved sample dataset to: {output_path}")
    print(f"Total product records  : {len(df)}")
    print(f"Distribution centres   : {df['distribution_centre'].nunique()}")
    print(f"Product categories     : {df['category'].nunique()}")
    print(f"Potential stockouts    : {low_stock} products")
    print(f"Potential overstocks   : {high_stock} products")
    print("\nFirst 5 rows:")
    print(df.head().to_string(index=False))


if __name__ == "__main__":
    main()
