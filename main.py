"""
WarehouseIQ — Predictive Inventory and Stock Optimization System
Case Study No. 144 | Main Pipeline Runner

Runs all 5 phases sequentially:
1. 01_data_preparation.py
2. 02_feature_engineering_clustering.py
3. 03_demand_forecasting_evaluation.py
4. 04_stock_replenishment_system.py
5. 05_rag_inventory_assistant.py
"""

import importlib


def main() -> None:
    """Execute Phases 1 through 5 in order."""
    phases = [
        "01_data_preparation",
        "02_feature_engineering_clustering",
        "03_demand_forecasting_evaluation",
        "04_stock_replenishment_system",
        "05_rag_inventory_assistant",
    ]
    for module_name in phases:
        module = importlib.import_module(module_name)
        module.main()
        print()


if __name__ == "__main__":
    main()
