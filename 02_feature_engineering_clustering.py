"""
Phase 2: Feature Engineering & Product Clustering (Tasks 144.2 & 144.3c)

This script:
1. Creates 5 easy-to-understand inventory features from the raw data.
2. Uses K-Means clustering to group products into:
   - Fast-Moving
   - Medium-Moving
   - Slow-Moving
3. Saves the enriched dataset to data/engineered_inventory.csv.
"""

from pathlib import Path
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add 5 practical inventory and demand features."""
    enriched = df.copy()

    # 1. Average units sold per day over the last 30 days
    enriched["daily_avg_sales"] = (enriched["past_30d_sales"] / 30.0).round(2)

    # 2. How many days the current stock will last at the current sales pace
    enriched["stock_cover_days"] = (
        enriched["current_stock"] / enriched["daily_avg_sales"].replace(0, 0.1)
    ).round(1)

    # 3. Peak season indicator (summer + holiday months)
    enriched["is_peak_season"] = enriched["month"].isin([5, 6, 10, 11, 12]).astype(int)

    # 4. Expected sales while waiting for a supplier delivery
    enriched["lead_time_demand"] = (
        enriched["daily_avg_sales"] * enriched["supplier_delivery_days"]
    ).round(1)

    # 5. Ratio of current stock to monthly sales (>2.0 often means overstocked)
    enriched["stock_to_sales_ratio"] = (
        enriched["current_stock"] / enriched["past_30d_sales"].replace(0, 1)
    ).round(2)

    return enriched


def cluster_products(df: pd.DataFrame) -> pd.DataFrame:
    """Group products into Slow, Medium, and Fast-Moving clusters using K-Means."""
    clustered = df.copy()

    cluster_inputs = clustered[["past_30d_sales", "stock_to_sales_ratio"]]
    scaled_inputs = StandardScaler().fit_transform(cluster_inputs)

    kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
    clustered["cluster_id"] = kmeans.fit_predict(scaled_inputs)

    # Sort clusters by average sales so labels are always consistent and readable
    avg_sales_by_cluster = (
        clustered.groupby("cluster_id")["past_30d_sales"].mean().sort_values()
    )
    label_order = ["Slow-Moving", "Medium-Moving", "Fast-Moving"]
    cluster_to_label = {
        cid: label_order[idx] for idx, cid in enumerate(avg_sales_by_cluster.index)
    }

    clustered["movement_segment"] = clustered["cluster_id"].map(cluster_to_label)
    return clustered


def main() -> None:
    """Load Phase 1 data, engineer features, cluster products, and save."""
    print("=" * 60)
    print("PHASE 2: FEATURE ENGINEERING & PRODUCT CLUSTERING")
    print("=" * 60)

    input_path = Path("data/warehouse_inventory.csv")
    output_path = Path("data/engineered_inventory.csv")

    if not input_path.exists():
        raise FileNotFoundError(
            f"Missing {input_path}. Please run 01_data_preparation.py first."
        )

    df = pd.read_csv(input_path)
    df = engineer_features(df)
    df = cluster_products(df)
    df.to_csv(output_path, index=False)

    print(f"Saved engineered dataset to: {output_path}")
    print("\nProduct Segments (K-Means Clustering):")
    summary = (
        df.groupby("movement_segment")[["past_30d_sales", "stock_cover_days"]]
        .mean()
        .round(1)
    )
    summary["product_count"] = df["movement_segment"].value_counts()
    print(summary.to_string())


if __name__ == "__main__":
    main()
