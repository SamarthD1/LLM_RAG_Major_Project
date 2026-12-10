# WarehouseIQ — Predictive Inventory & Stock Optimization System

**Case Study No. 144** | **Subject:** LLMs, RAG & Agentic AI (B.Tech CSE 2024–28)

WarehouseIQ manages 25 distribution centres and faces two key challenges:
1. **Overstocking** slow-moving products.
2. **Stock shortages** of high-demand products.

This project implements a beginner-friendly, 5-phase machine learning and RAG pipeline to forecast demand, segment products, automate stock replenishment, and answer natural-language inventory questions.

---

## Project Structure

| File | Phase / Purpose |
| --- | --- |
| `01_data_preparation.py` | **Phase 1:** Generates sample WarehouseIQ inventory data and explores stockouts/overstocks (Task 144.1). |
| `02_feature_engineering_clustering.py` | **Phase 2:** Engineers 5 demand/inventory features and clusters products into Fast, Medium, and Slow-Moving segments (Tasks 144.2 & 144.3c). |
| `03_demand_forecasting_evaluation.py` | **Phase 3:** Trains and compares Linear Regression, Random Forest, and XGBoost (with GradientBoosting fallback) using MAE (Tasks 144.3a & 144.3b). |
| `04_stock_replenishment_system.py` | **Phase 4:** Computes safety stock, reorder points, and automatic replenishment actions (Task 144.4). |
| `05_rag_inventory_assistant.py` | **Phase 5 (Bonus RAG):** Retrieval-Augmented Generation Q&A assistant over the replenishment recommendations. |
| `app.py` | **Viva Presentation UI:** Interactive Streamlit dashboard for all 5 phases + live RAG Q&A. |
| `main.py` | Runs all 5 phases sequentially end-to-end. |
| `Case_Study_144_Report.md` | Written report answering Tasks 144.1 – 144.4 for submission. |
| `requirements.txt` | Required Python libraries. |

---

## How to Run

1. Install dependencies (if needed):
   ```bash
   pip install -r requirements.txt
   ```
   *(If `xgboost` is not installed, Phase 3 automatically uses scikit-learn's `GradientBoostingRegressor` as a fallback.)*

2. Run each phase individually:
   ```bash
   python3 01_data_preparation.py
   python3 02_feature_engineering_clustering.py
   python3 03_demand_forecasting_evaluation.py
   python3 04_stock_replenishment_system.py
   python3 05_rag_inventory_assistant.py
   ```

   Or run the full pipeline at once:
   ```bash
   python3 main.py
   ```

3. Launch the Viva Presentation UI (Streamlit):
   ```bash
   streamlit run app.py
   ```
