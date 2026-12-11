"""
Phase 3: Demand Forecasting & Model Evaluation (Tasks 144.3a & 144.3b)

1. Trains 3 regression models to predict product demand:
   - Linear Regression
   - Random Forest
   - XGBoost (falls back to scikit-learn GradientBoosting if xgboost isn't installed)
2. Compares them using Mean Absolute Error (MAE).
3. Uses the best model to save predictions to data/predictions.csv.
"""

import importlib
import importlib.util
from pathlib import Path
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


def build_models() -> dict[str, object]:
    """Return the 3 forecasting models to compare."""
    boosted_model = None
    boosted_name = "Gradient Boosting (XGBoost fallback)"

    if importlib.util.find_spec("xgboost") is not None:
        try:
            xgb_module = importlib.import_module("xgboost")
            boosted_model = xgb_module.XGBRegressor(
                n_estimators=120, max_depth=4, learning_rate=0.08, random_state=42
            )
            boosted_name = "XGBoost"
        except Exception:
            boosted_model = None

    if boosted_model is None:
        boosted_model = GradientBoostingRegressor(
            n_estimators=120, max_depth=4, learning_rate=0.08, random_state=42
        )

    return {
        "Linear Regression": LinearRegression(),
        "Random Forest": RandomForestRegressor(n_estimators=100, random_state=42),
        boosted_name: boosted_model,
    }


def main() -> None:
    """Train, evaluate, and save predictions from the best forecasting model."""
    print("=" * 60)
    print("PHASE 3: DEMAND FORECASTING & MODEL EVALUATION")
    print("=" * 60)

    input_path = Path("data/engineered_inventory.csv")
    output_path = Path("data/predictions.csv")

    if not input_path.exists():
        raise FileNotFoundError(
            f"Missing {input_path}. Please run 02_feature_engineering_clustering.py first."
        )

    df = pd.read_csv(input_path)

    numeric_features = [
        "month",
        "unit_price",
        "promotion_active",
        "supplier_delivery_days",
        "past_30d_sales",
        "daily_avg_sales",
        "is_peak_season",
        "lead_time_demand",
    ]
    categorical_features = ["category"]

    X = df[numeric_features + categorical_features]
    y = df["actual_demand"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features),
            ("num", "passthrough", numeric_features),
        ]
    )

    results = []
    trained_pipelines = {}

    for name, estimator in build_models().items():
        pipeline = Pipeline(
            steps=[("preprocessor", preprocessor), ("model", estimator)]
        )
        pipeline.fit(X_train, y_train)
        preds = pipeline.predict(X_test)
        mae = mean_absolute_error(y_test, preds)
        results.append({"Model": name, "MAE (units)": round(mae, 2)})
        trained_pipelines[name] = pipeline

    results_df = pd.DataFrame(results).sort_values("MAE (units)")
    best_model_name = results_df.iloc[0]["Model"]
    best_pipeline = trained_pipelines[best_model_name]

    print("\nModel Comparison (Lower MAE = Better):")
    print(results_df.to_string(index=False))
    print(f"\nBest Model Selected: {best_model_name}")

    df["predicted_demand"] = best_pipeline.predict(X).round(0).astype(int)
    df.to_csv(output_path, index=False)
    print(f"Saved demand predictions to: {output_path}")


if __name__ == "__main__":
    main()
