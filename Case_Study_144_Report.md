# Case Study 144 — Simple Written Answers (WarehouseIQ)

## Task 144.1 – Inventory Analytics
**How predictive analytics helps maintain appropriate stock levels:**
- Instead of guessing or ordering fixed amounts, predictive analytics uses past sales, seasonality, and supplier delivery times to forecast how many units each distribution centre will actually need.
- This prevents **stockouts** on fast-selling items (avoiding lost sales) and prevents **overstocking** on slow-selling items (reducing storage and holding costs).

---

## Task 144.2 – Feature Engineering
**(a) Five useful features for predicting product demand:**
1. **Past 30-day sales / Daily average sales** – Shows the recent baseline demand of the product.
2. **Month / Peak season flag** – Captures seasonal spikes (like holiday or summer shopping).
3. **Supplier delivery time (lead time in days)** – Determines how long existing stock must last before a new shipment arrives.
4. **Promotion active (Yes/No)** – Discounts and campaigns cause sudden jumps in demand.
5. **Stock-to-sales ratio** – Compares current inventory against recent sales to spot overstock or shortage risk early.

**(b) How supplier delivery time affects inventory planning:**
- If a supplier takes 15 days to deliver, the warehouse must keep enough stock to cover those 15 days of sales *plus* a small safety buffer. Longer or unpredictable delivery times require higher reorder points so shelves do not go empty while waiting.

**(c) Importance of identifying slow-moving products:**
- Slow-moving products tie up cash, occupy valuable warehouse space across the 25 distribution centres, and risk expiring or becoming obsolete. Identifying them early lets the business stop reordering them or clear them out with discounts.

---

## Task 144.3 – Model Evaluation
**(a) Best-performing forecasting model:**
- **XGBoost** is the best model from the case study benchmarks because it achieved the **lowest MAE (8 units)** and the **highest inventory cost reduction (22%)** compared to Random Forest (MAE 12, 15% reduction) and Linear Regression (MAE 18, 8% reduction).

**(b) How MAE (Mean Absolute Error) measures prediction error:**
- MAE measures the average absolute difference between the **actual demand** and the **predicted demand**, in the same units as the product.
- For example, an MAE of **8 units** means that, on average, the model's prediction is off by ±8 units. Lower MAE means more accurate forecasts.

**(c) How clustering groups products based on sales patterns:**
- Unsupervised clustering (like **K-Means**) looks at features such as monthly sales volume and stock-to-sales ratio to automatically group products into segments—such as **Fast-Moving**, **Medium-Moving**, and **Slow-Moving**—so each group can follow a tailored stocking rule.

---

## Task 144.4 – Business Implementation
**How the system generates automatic stock replenishment recommendations:**
1. **Forecast demand:** The winning model (XGBoost) predicts next-period demand for each product at each distribution centre.
2. **Set safety stock & reorder point:** Using supplier delivery time and movement segment, the system computes:
   $$\text{Reorder Point} = (\text{Predicted Daily Demand} \times \text{Supplier Delivery Days}) + \text{Safety Stock}$$
3. **Trigger actions automatically:**
   - If `current_stock <= reorder_point` → trigger **REORDER NOW** for `target_stock - current_stock` units.
   - If a slow-moving item has excess stock → flag **OVERSTOCK / DISCOUNT**.
   - Otherwise → mark **HEALTHY** (no order needed).
