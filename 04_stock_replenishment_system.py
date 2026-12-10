"""
Phase 4: Automatic Stock Replenishment & Optimization (Task 144.4)

This script turns demand predictions into clear business actions:
1. Calculates Safety Stock (extra buffer based on product movement speed).
2. Calculates Reorder Point (demand during supplier delivery + safety stock).
3. Flags products as:
   - REORDER NOW (risk of stockout)
   - OVERSTOCK / DISCOUNT (slow-moving excess stock)
   - HEALTHY (stock level is appropriate)
4. Saves recommendations to data/replenishment_recommendations.csv.
"""

from pathlib import Path
import numpy as np
import pandas as pd

SAFETY_DAYS_BY_SEGMENT = {
    "Fast-Moving": 5,
    "Medium-Moving": 3,
    "Slow-Moving": 1,
}


def compute_replenishment_plan(df: pd.DataFrame) -> pd.DataFrame:
    """Compute reorder points, order quantities, and stock status."""
    plan = df.copy()

    predicted_daily_demand = plan["predicted_demand"] / 30.0
    safety_days = plan["movement_segment"].map(SAFETY_DAYS_BY_SEGMENT).fillna(3)

    plan["safety_stock"] = np.ceil(predicted_daily_demand * safety_days).astype(int)
    plan["reorder_point"] = np.ceil(
        predicted_daily_demand * plan["supplier_delivery_days"] + plan["safety_stock"]
    ).astype(int)
    plan["target_stock"] = plan["predicted_demand"] + plan["safety_stock"]

    needs_reorder = plan["current_stock"] <= plan["reorder_point"]
    is_overstocked = (plan["movement_segment"] == "Slow-Moving") & (
        plan["current_stock"] > plan["target_stock"] * 1.8
    )

    plan["stock_status"] = np.where(
        needs_reorder,
        "REORDER NOW",
        np.where(is_overstocked, "OVERSTOCK / DISCOUNT", "HEALTHY"),
    )

    plan["recommended_order_qty"] = np.where(
        needs_reorder,
        np.maximum(0, plan["target_stock"] - plan["current_stock"]),
        0,
    ).astype(int)

    return plan


def main() -> None:
    """Generate and display the Phase 4 replenishment recommendations."""
    print("=" * 60)
    print("PHASE 4: AUTOMATIC STOCK REPLENISHMENT RECOMMENDATIONS")
    print("=" * 60)

    input_path = Path("data/predictions.csv")
    output_path = Path("data/replenishment_recommendations.csv")

    if not input_path.exists():
        raise FileNotFoundError(
            f"Missing {input_path}. Please run 03_demand_forecasting_evaluation.py first."
        )

    df = pd.read_csv(input_path)
    plan = compute_replenishment_plan(df)
    plan.to_csv(output_path, index=False)

    print(f"Saved replenishment plan to: {output_path}")
    print("\nInventory Action Summary:")
    print(plan["stock_status"].value_counts().to_string())

    sample_cols = [
        "product_id",
        "distribution_centre",
        "movement_segment",
        "current_stock",
        "predicted_demand",
        "reorder_point",
        "stock_status",
        "recommended_order_qty",
    ]

    print("\nSample 'REORDER NOW' Products (Top 5):")
    reorders = plan[plan["stock_status"] == "REORDER NOW"][sample_cols].head(5)
    print(reorders.to_string(index=False))

    print("\nSample 'OVERSTOCK / DISCOUNT' Products (Top 5):")
    overstocks = plan[plan["stock_status"] == "OVERSTOCK / DISCOUNT"][sample_cols].head(5)
    print(overstocks.to_string(index=False))


if __name__ == "__main__":
    main()
