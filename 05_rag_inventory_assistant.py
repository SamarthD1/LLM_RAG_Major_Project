"""
Phase 5: LLM + RAG Inventory Assistant (Case Study 144)

This script builds a complete Retrieval-Augmented Generation (RAG) assistant
on top of Phase 4's output (data/replenishment_recommendations.csv):
1. Converts each product's inventory record into a searchable text document.
2. Indexes those documents using TF-IDF vectors (Retrieval).
3. Sends the retrieved records + user question to Groq LLM (Generation).
4. Automatically falls back to a local template if no API key or internet is available.
"""

import os
from pathlib import Path
import re
import pandas as pd
import requests
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

GROQ_API_URL = "https://api.groq.com/openai/v1/chat/completions"
DEFAULT_GROQ_MODEL = "openai/gpt-oss-20b"


def load_env_file(env_path: Path = Path(".env")) -> None:
    """Load key=value pairs from .env into os.environ if not already set."""
    if not env_path.exists():
        return
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


def build_knowledge_base(df: pd.DataFrame) -> list[str]:
    """Turn each inventory row into a plain-English document for retrieval."""
    documents = []
    for row in df.itertuples(index=False):
        doc = (
            f"Product {row.product_id} at distribution centre {row.distribution_centre} "
            f"in category {row.category} ({row.movement_segment}): "
            f"current stock is {row.current_stock} units, "
            f"predicted demand is {row.predicted_demand} units, "
            f"reorder point is {row.reorder_point} units, "
            f"supplier delivery takes {row.supplier_delivery_days} days, "
            f"status is {row.stock_status}, "
            f"recommended order quantity is {row.recommended_order_qty} units."
        )
        documents.append(doc)
    return documents


class InventoryRAGAssistant:
    """RAG assistant using TF-IDF retrieval + Groq LLM generation."""

    def __init__(self, df: pd.DataFrame, api_key: str | None = None) -> None:
        """Index inventory records with TF-IDF and load Groq API settings."""
        load_env_file()
        self.df = df
        self.documents = build_knowledge_base(df)
        self.vectorizer = TfidfVectorizer(stop_words="english")
        self.doc_matrix = self.vectorizer.fit_transform(self.documents)
        self.api_key = api_key or os.getenv("GROQ_API_KEY", "")
        self.model = os.getenv("GROQ_MODEL", DEFAULT_GROQ_MODEL)
        self.last_source = "Offline Fallback"

    def retrieve(self, query: str, top_k: int = 5) -> pd.DataFrame:
        """Retrieve the top_k most relevant inventory records for a question."""
        filtered_indices = self._apply_exact_filters(query)
        query_vec = self.vectorizer.transform([query])

        if filtered_indices is not None and len(filtered_indices) > 0:
            sub_df = self.df.iloc[filtered_indices]
            if any(kw in query.lower() for kw in ("less", "low", "lowest", "out of stock", "shortage")):
                return sub_df.sort_values("current_stock", ascending=True).head(top_k)
            sub_matrix = self.doc_matrix[filtered_indices]
            scores = cosine_similarity(query_vec, sub_matrix).flatten()
            ranked_positions = scores.argsort()[::-1][:top_k]
            chosen_indices = [filtered_indices[pos] for pos in ranked_positions]
        else:
            scores = cosine_similarity(query_vec, self.doc_matrix).flatten()
            if scores.max() <= 0.0:
                inventory_hints = (
                    "stock",
                    "stocks",
                    "inventory",
                    "product",
                    "products",
                    "item",
                    "items",
                    "warehouse",
                    "demand",
                    "order",
                    "category",
                    "categories",
                    "how many",
                    "total",
                )
                if any(hint in query.lower() for hint in inventory_hints):
                    return self.df.head(top_k)
                return self.df.iloc[[]]
            chosen_indices = scores.argsort()[::-1][:top_k].tolist()

        return self.df.iloc[chosen_indices]

    def _apply_exact_filters(self, query: str) -> list[int] | None:
        """Narrow down records if the user mentions a specific DC, product, or status."""
        mask = pd.Series(True, index=self.df.index)
        matched_any = False

        dc_match = re.search(r"\bDC_\d{2}\b", query.upper())
        if dc_match:
            mask &= self.df["distribution_centre"] == dc_match.group(0)
            matched_any = True

        prod_match = re.search(r"\bPROD_\d{4}\b", query.upper())
        if prod_match:
            mask &= self.df["product_id"] == prod_match.group(0)
            matched_any = True

        q_lower = query.lower()
        if any(
            kw in q_lower
            for kw in (
                "reorder",
                "restock",
                "shortage",
                "out of stock",
                "stockout",
                "low stock",
                "running low",
                "less",
                "lowest",
            )
        ):
            mask &= self.df["stock_status"] == "REORDER NOW"
            matched_any = True
        elif any(kw in q_lower for kw in ("overstock", "discount", "excess")):
            mask &= self.df["stock_status"] == "OVERSTOCK / DISCOUNT"
            matched_any = True

        if "fast-moving" in q_lower or "fast moving" in q_lower:
            mask &= self.df["movement_segment"] == "Fast-Moving"
            matched_any = True
        elif "slow-moving" in q_lower or "slow moving" in q_lower:
            mask &= self.df["movement_segment"] == "Slow-Moving"
            matched_any = True
        elif "medium-moving" in q_lower or "medium moving" in q_lower:
            mask &= self.df["movement_segment"] == "Medium-Moving"
            matched_any = True

        category_aliases = {
            "electronic": "Electronics",
            "electronics": "Electronics",
            "grocery": "Groceries",
            "groceries": "Groceries",
            "apparel": "Apparel",
            "clothes": "Apparel",
            "clothing": "Apparel",
            "home goods": "Home_Goods",
            "home_goods": "Home_Goods",
            "health care": "Health_Care",
            "health_care": "Health_Care",
            "healthcare": "Health_Care",
            "medical": "Health_Care",
            "medicine": "Health_Care",
        }
        for alias, canonical_cat in category_aliases.items():
            if alias in q_lower:
                mask &= self.df["category"] == canonical_cat
                matched_any = True
                break

        if not matched_any:
            return None
        return self.df.index[mask].tolist()

    def _build_dataset_summary(self, query: str) -> str:
        """Provide exact dataset-wide counts so aggregation ('how many') queries are accurate."""
        status_counts = self.df["stock_status"].value_counts().to_dict()
        cat_counts = self.df["category"].value_counts().to_dict()
        seg_counts = self.df["movement_segment"].value_counts().to_dict()
        filtered = self._apply_exact_filters(query)
        matched_line = (
            f"Exact records matching query filters: {len(filtered)}"
            if filtered is not None
            else "Exact records matching query filters: N/A"
        )
        return (
            f"Total products: {len(self.df)} | "
            f"Status counts: {status_counts} | "
            f"Category counts: {cat_counts} | "
            f"Segment counts: {seg_counts} | "
            f"{matched_line}"
        )

    def _call_groq_llm(self, query: str, context_docs: list[str]) -> str:
        """Send retrieved inventory context and user question to Groq LLM."""
        context_block = "\n".join(f"- {doc}" for doc in context_docs)
        summary_block = self._build_dataset_summary(query)
        payload = {
            "model": self.model,
            "temperature": 0.2,
            "max_tokens": 1024,
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "You are WarehouseIQ, an inventory optimization assistant. "
                        "Answer the user's question concisely using ONLY the Dataset Summary "
                        "and Retrieved Inventory Records below. For 'how many' or total count "
                        "questions, use the Dataset Summary counts. For specific product/DC "
                        "questions, include product IDs, distribution centres, stock status, "
                        "and recommended order quantities. If the question is unrelated to "
                        "inventory or WarehouseIQ, politely state that you only answer "
                        "WarehouseIQ inventory questions."
                    ),
                },
                {
                    "role": "user",
                    "content": (
                        f"Dataset Summary:\n{summary_block}\n\n"
                        f"Retrieved Top-K Inventory Records:\n{context_block}\n\n"
                        f"Question: {query}"
                    ),
                },
            ],
        }
        response = requests.post(
            GROQ_API_URL,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
            json=payload,
            timeout=20,
        )
        response.raise_for_status()
        return response.json()["choices"][0]["message"]["content"].strip()

    def _format_fallback(self, results: pd.DataFrame) -> str:
        """Format retrieved records cleanly when running without an LLM call."""
        lines = [f"Found {len(results)} relevant inventory record(s):"]
        for row in results.itertuples(index=False):
            lines.append(
                f"  - {row.product_id} ({row.distribution_centre}, {row.category}, "
                f"{row.movement_segment}): Stock={row.current_stock}, "
                f"Predicted Demand={row.predicted_demand}, "
                f"Status={row.stock_status}, Order Qty={row.recommended_order_qty}"
            )
        return "\n".join(lines)

    def answer(self, query: str, top_k: int = 5) -> str:
        """Retrieve relevant records and generate a grounded answer via Groq LLM."""
        results = self.retrieve(query, top_k=top_k)
        if results.empty:
            self.last_source = "Guardrail (Out of Scope)"
            return (
                "I can only answer questions about WarehouseIQ inventory, products, "
                "distribution centres, and stock recommendations. Try asking about a "
                "product (e.g., `PROD_0013`), a distribution centre (e.g., `DC_19`), "
                "or reorder/overstock items."
            )

        context_docs = [self.documents[idx] for idx in results.index]
        if self.api_key:
            try:
                llm_reply = self._call_groq_llm(query, context_docs)
                self.last_source = f"Groq LLM ({self.model})"
                return llm_reply
            except (requests.RequestException, KeyError, ValueError) as exc:
                self.last_source = f"Offline Fallback ({type(exc).__name__})"
                return self._format_fallback(results)

        self.last_source = "Offline Fallback (No API Key)"
        return self._format_fallback(results)


def main(interactive: bool = False) -> None:
    """Run sample RAG queries and optionally start an interactive Q&A loop."""
    print("=" * 60)
    print("PHASE 5: LLM + RAG INVENTORY ASSISTANT")
    print("=" * 60)

    input_path = Path("data/replenishment_recommendations.csv")
    if not input_path.exists():
        raise FileNotFoundError(
            f"Missing {input_path}. Please run 04_stock_replenishment_system.py first."
        )

    df = pd.read_csv(input_path)
    assistant = InventoryRAGAssistant(df)

    sample_questions = [
        "Which products in DC_19 need reorder now?",
        "Show slow-moving overstock items to discount",
        "What is the stock status of PROD_0013?",
    ]

    for question in sample_questions:
        print(f"\nQ: {question}")
        reply = assistant.answer(question, top_k=3)
        print(f"[{assistant.last_source}]\n{reply}")

    if interactive:
        print("\nType your own inventory question (or 'exit' to quit):")
        while True:
            user_query = input("\nAsk WarehouseIQ > ").strip()
            if user_query.lower() in {"exit", "quit", "q"}:
                print("Goodbye!")
                break
            if user_query:
                reply = assistant.answer(user_query, top_k=5)
                print(f"\n[{assistant.last_source}]\n{reply}")


if __name__ == "__main__":
    main(interactive=True)
