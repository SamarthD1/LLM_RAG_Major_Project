"""
WarehouseIQ — Viva Presentation UI (Streamlit)
Case Study No. 144 | LLMs, RAG & Agentic AI

Run with:
    streamlit run app.py
"""

import importlib
from pathlib import Path
import pandas as pd
import streamlit as st

rag_module = importlib.import_module("05_rag_inventory_assistant")
InventoryRAGAssistant = rag_module.InventoryRAGAssistant

DATA_FILE = Path("data/replenishment_recommendations.csv")


def run_ml_pipeline() -> None:
    """Run Phases 1 to 4 to generate fresh inventory & replenishment data."""
    for module_name in [
        "01_data_preparation",
        "02_feature_engineering_clustering",
        "03_demand_forecasting_evaluation",
        "04_stock_replenishment_system",
    ]:
        module = importlib.import_module(module_name)
        module.main()


@st.cache_data
def load_recommendations() -> pd.DataFrame:
    """Load Phase 4 recommendations CSV (running pipeline first if missing)."""
    if not DATA_FILE.exists():
        run_ml_pipeline()
    return pd.read_csv(DATA_FILE)


def inject_bright_styles() -> None:
    """Apply bright, clean card and header styling for viva presentations."""
    st.markdown(
        """
        <style>
        .hero-banner {
            background: linear-gradient(135deg, #EFF6FF 0%, #DBEAFE 100%);
            border: 1px solid #BFDBFE;
            border-radius: 12px;
            padding: 1.25rem 1.5rem;
            margin-bottom: 1.25rem;
        }
        .hero-badge {
            display: inline-block;
            background-color: #2563EB;
            color: #FFFFFF;
            font-size: 0.78rem;
            font-weight: 600;
            padding: 0.2rem 0.65rem;
            border-radius: 999px;
            margin-bottom: 0.45rem;
        }
        .hero-title {
            color: #0F172A;
            font-size: 1.75rem;
            font-weight: 700;
            margin: 0;
        }
        .hero-sub {
            color: #334155;
            font-size: 0.95rem;
            margin-top: 0.25rem;
            margin-bottom: 0;
        }
        div[data-testid="stMetric"] {
            background-color: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 10px;
            padding: 0.85rem 1rem;
            box-shadow: 0 1px 3px rgba(15, 23, 42, 0.05);
        }
        .status-pill {
            display: inline-block;
            padding: 0.25rem 0.75rem;
            border-radius: 999px;
            font-size: 0.82rem;
            font-weight: 600;
            margin-top: 0.25rem;
        }
        .status-online {
            background-color: #DCFCE7;
            color: #166534;
            border: 1px solid #BBF7D0;
        }
        .status-offline {
            background-color: #FEF3C7;
            color: #92400E;
            border: 1px solid #FDE68A;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def main() -> None:
    """Render the bright, structured Streamlit dashboard for the viva."""
    st.set_page_config(
        page_title="WarehouseIQ — Case Study 144",
        page_icon="📦",
        layout="wide",
    )
    inject_bright_styles()

    st.markdown(
        """
        <div class="hero-banner">
            <h1 class="hero-title">📦 WarehouseIQ — Predictive Inventory & RAG System</h1>
            <p class="hero-sub">
                Demand Forecasting • K-Means Clustering • Automated Stock Replenishment • RAG Q&A Assistant
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    df = load_recommendations()

    st.sidebar.subheader("Filters")
    selected_dc = st.sidebar.selectbox(
        "Distribution Centre",
        options=["All"] + sorted(df["distribution_centre"].unique().tolist()),
    )
    selected_cat = st.sidebar.selectbox(
        "Product Category",
        options=["All"] + sorted(df["category"].unique().tolist()),
    )

    filtered_df = df.copy()
    if selected_dc != "All":
        filtered_df = filtered_df[filtered_df["distribution_centre"] == selected_dc]
    if selected_cat != "All":
        filtered_df = filtered_df[filtered_df["category"] == selected_cat]

    # Top KPI row
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Products", len(filtered_df))
    col2.metric("Reorder Now", int((filtered_df["stock_status"] == "REORDER NOW").sum()))
    col3.metric(
        "Overstock / Discount",
        int((filtered_df["stock_status"] == "OVERSTOCK / DISCOUNT").sum()),
    )
    col4.metric("Healthy Stock", int((filtered_df["stock_status"] == "HEALTHY").sum()))

    st.markdown("")

    tab1, tab2, tab3, tab4 = st.tabs(
        [
            "📊 1. Stock Overview",
            "🧩 2. Clustering & Features",
            "📈 3. Forecasting & MAE",
            "🤖 4. RAG Assistant",
        ]
    )

    # --- TAB 1: Overview & Replenishment ---
    with tab1:
        left, right = st.columns([1, 2])
        with left:
            with st.container(border=True):
                st.subheader("Stock Status Breakdown")
                st.bar_chart(filtered_df["stock_status"].value_counts(), color="#2563EB")
        with right:
            with st.container(border=True):
                st.subheader("Actionable Replenishment Plan")
                action_filter = st.selectbox(
                    "Filter by Action Status",
                    options=["All", "REORDER NOW", "OVERSTOCK / DISCOUNT", "HEALTHY"],
                )
                display_df = (
                    filtered_df
                    if action_filter == "All"
                    else filtered_df[filtered_df["stock_status"] == action_filter]
                )
                cols = [
                    "product_id",
                    "distribution_centre",
                    "category",
                    "movement_segment",
                    "current_stock",
                    "predicted_demand",
                    "reorder_point",
                    "stock_status",
                    "recommended_order_qty",
                ]
                st.dataframe(display_df[cols], use_container_width=True, hide_index=True)

    # --- TAB 2: Feature Engineering & K-Means Clustering ---
    with tab2:
        left, right = st.columns(2)
        with left:
            with st.container(border=True):
                st.subheader("K-Means Movement Segments")
                seg_summary = (
                    filtered_df.groupby("movement_segment")[
                        ["past_30d_sales", "stock_cover_days", "lead_time_demand"]
                    ]
                    .mean()
                    .round(1)
                )
                seg_summary["product_count"] = filtered_df["movement_segment"].value_counts()
                st.dataframe(seg_summary, use_container_width=True)
        with right:
            with st.container(border=True):
                st.subheader("Products per Segment")
                st.bar_chart(filtered_df["movement_segment"].value_counts(), color="#0EA5E9")

        with st.container(border=True):
            st.subheader("Engineered Features Sample (Top 25)")
            feat_cols = [
                "product_id",
                "category",
                "movement_segment",
                "daily_avg_sales",
                "stock_cover_days",
                "is_peak_season",
                "lead_time_demand",
                "stock_to_sales_ratio",
            ]
            st.dataframe(filtered_df[feat_cols].head(25), use_container_width=True, hide_index=True)

    # --- TAB 3: Forecasting & Model Comparison ---
    with tab3:
        left, right = st.columns([1, 1.4])
        with left:
            with st.container(border=True):
                st.subheader("Case Study Model Benchmarks")
                benchmark_df = pd.DataFrame(
                    {
                        "Model": ["Linear Regression", "Random Forest", "XGBoost (Best)"],
                        "MAE (units)": [18, 12, 8],
                        "Cost Reduction (%)": [8, 15, 22],
                    }
                )
                st.dataframe(benchmark_df, use_container_width=True, hide_index=True)
                st.bar_chart(benchmark_df.set_index("Model")["MAE (units)"], color="#2563EB")

                mae_local = (
                    (filtered_df["actual_demand"] - filtered_df["predicted_demand"])
                    .abs()
                    .mean()
                )
                st.metric("Local Pipeline MAE (Filtered)", f"{mae_local:.2f} units")

        with right:
            with st.container(border=True):
                st.subheader("Actual vs. Predicted Demand (Sample)")
                pred_cols = [
                    "product_id",
                    "distribution_centre",
                    "category",
                    "past_30d_sales",
                    "actual_demand",
                    "predicted_demand",
                ]
                st.dataframe(
                    filtered_df[pred_cols].head(30),
                    use_container_width=True,
                    hide_index=True,
                )

    # --- TAB 4: RAG Inventory Assistant ---
    with tab4:
        assistant = InventoryRAGAssistant(df)
        if "chat_history" not in st.session_state:
            st.session_state["chat_history"] = []

        # Top control bar for the Assistant
        with st.container(border=True):
            h_left, h_mid, h_right = st.columns([2.5, 1, 0.8])
            with h_left:
                st.subheader("🤖 WarehouseIQ AI Assistant")
                if assistant.api_key:
                    st.markdown(
                        f'<span class="status-pill status-online">🟢 Groq LLM Active • {assistant.model}</span>',
                        unsafe_allow_html=True,
                    )
                else:
                    st.markdown(
                        '<span class="status-pill status-offline">🟡 Offline Fallback Mode (No API Key)</span>',
                        unsafe_allow_html=True,
                    )
            with h_mid:
                top_k = st.slider("Top-K Context", min_value=1, max_value=10, value=5)
            with h_right:
                st.markdown("<br>", unsafe_allow_html=True)
                if st.button("🗑️ Clear Chat", use_container_width=True):
                    st.session_state["chat_history"] = []
                    st.rerun()

            st.caption("Quick Viva Demo Prompts:")
            sample_qs = [
                "Which products in DC_19 need reorder now?",
                "Show slow-moving overstock items to discount",
                "What is the stock status of PROD_0013?",
                "Which Fast-Moving items need restocking?",
            ]
            q_cols = st.columns(len(sample_qs))
            clicked_prompt = None
            for idx, sample_q in enumerate(sample_qs):
                if q_cols[idx].button(sample_q, use_container_width=True, key=f"qbtn_{idx}"):
                    clicked_prompt = sample_q

        # Chat conversation area
        with st.container(border=True):
            if not st.session_state["chat_history"] and not clicked_prompt:
                with st.chat_message("assistant"):
                    st.markdown(
                        "Hello! I am **WarehouseIQ Assistant**. Ask me any question about "
                        "product stock levels, reorder quantities, or slow-moving overstock items, "
                        "or click one of the **Quick Viva Demo Prompts** above."
                    )

            for turn in st.session_state["chat_history"]:
                with st.chat_message("user"):
                    st.markdown(turn["question"])
                with st.chat_message("assistant"):
                    st.caption(f"Engine: {turn['source']}")
                    st.markdown(turn["answer"])
                    with st.expander("📄 View Retrieved Source Records (RAG Context)"):
                        st.dataframe(turn["records"], use_container_width=True, hide_index=True)

            active_prompt = clicked_prompt
            if not active_prompt and st.session_state.get("pending_prompt"):
                active_prompt = st.session_state.pop("pending_prompt")

            if active_prompt:
                with st.chat_message("user"):
                    st.markdown(active_prompt)
                with st.chat_message("assistant"):
                    with st.spinner("Retrieving inventory context & generating answer..."):
                        reply = assistant.answer(active_prompt, top_k=top_k)
                        retrieved = assistant.retrieve(active_prompt, top_k=top_k)
                        source_cols = [
                            "product_id",
                            "distribution_centre",
                            "category",
                            "movement_segment",
                            "current_stock",
                            "predicted_demand",
                            "stock_status",
                            "recommended_order_qty",
                        ]
                        records_df = retrieved[source_cols]

                    st.caption(f"Engine: {assistant.last_source}")
                    st.markdown(reply)
                    with st.expander("📄 View Retrieved Source Records (RAG Context)"):
                        st.dataframe(records_df, use_container_width=True, hide_index=True)

                st.session_state["chat_history"].append(
                    {
                        "question": active_prompt,
                        "answer": reply,
                        "source": assistant.last_source,
                        "records": records_df,
                    }
                )

            # Input bar always pinned at the bottom below all messages
            with st.form("rag_chat_form", clear_on_submit=True):
                in_col, btn_col = st.columns([5, 1])
                with in_col:
                    typed_prompt = st.text_input(
                        "Ask WarehouseIQ",
                        placeholder="e.g., Which products in DC_19 need reorder now?",
                        label_visibility="collapsed",
                    )
                with btn_col:
                    submitted = st.form_submit_button("Send ➤", use_container_width=True, type="primary")

            if submitted and typed_prompt.strip():
                st.session_state["pending_prompt"] = typed_prompt.strip()
                st.rerun()


if __name__ == "__main__":
    main()
