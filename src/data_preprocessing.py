"""Data preprocessing module for social commerce platform.

Contains helpers for parsing timestamps, mapping weights, splitting train/test,
creating item-category mappings, and exporting pre-aggregated dashboard summaries.
"""

from __future__ import annotations

import os
from pathlib import Path
import pandas as pd
import numpy as np


def preprocess_events(events_df: pd.DataFrame, weights: dict[str, float] | None = None) -> pd.DataFrame:
    """Clean events, map event weights, drop NaNs, and cast visitor/item IDs to int."""
    if weights is None:
        weights = {"view": 1.0, "addtocart": 3.0, "transaction": 5.0}

    df = events_df.copy()
    df["timestamp"] = pd.to_numeric(df["timestamp"], errors="coerce")
    df["event_weight"] = df["event"].map(weights).fillna(0.0)
    df = df.dropna(subset=["timestamp", "visitorid", "itemid"]).copy()
    df["visitorid"] = df["visitorid"].astype(int)
    df["itemid"] = df["itemid"].astype(int)
    df["datetime"] = pd.to_datetime(df["timestamp"], unit="ms")
    return df


def get_weighted_interactions(events_df: pd.DataFrame) -> pd.DataFrame:
    """Group by visitorid and itemid and sum the weights to create an interaction score."""
    interactions = (
        events_df.groupby(["visitorid", "itemid"], as_index=False)["event_weight"]
        .sum()
        .rename(columns={"event_weight": "interaction_score"})
    )
    return interactions


def time_based_split(events_df: pd.DataFrame, train_ratio: float = 0.8) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split events by time (quantile threshold) to prevent temporal data leakage."""
    cutoff = events_df["timestamp"].quantile(train_ratio)
    train_events = events_df[events_df["timestamp"] <= cutoff].copy()
    test_events = events_df[events_df["timestamp"] > cutoff].copy()
    return train_events, test_events


def get_test_truth(test_events_df: pd.DataFrame) -> pd.Series:
    """Get mapping of visitorid to the set of transacted itemids in the test set."""
    test_truth = (
        test_events_df[test_events_df["event"] == "transaction"]
        .groupby("visitorid")["itemid"]
        .apply(lambda s: set(s.tolist()))
    )
    return test_truth


def build_item_category_map(item_properties_df: pd.DataFrame) -> pd.DataFrame:
    """Extract latest categoryid for each item from the properties dataset."""
    item_category_map = (
        item_properties_df.loc[item_properties_df["property"] == "categoryid", ["timestamp", "itemid", "value"]]
        .sort_values(["itemid", "timestamp"])
        .drop_duplicates(subset=["itemid"], keep="last")
        .rename(columns={"value": "categoryid"})
    )
    item_category_map["categoryid"] = pd.to_numeric(item_category_map["categoryid"], errors="coerce")
    item_category_map = item_category_map.dropna(subset=["categoryid"]).copy()
    item_category_map["categoryid"] = item_category_map["categoryid"].astype(int)
    return item_category_map


def save_dashboard_summaries(
    events: pd.DataFrame,
    item_category_map: pd.DataFrame | None = None,
    category_tree: pd.DataFrame | None = None,
    metrics_df: pd.DataFrame | None = None,
    uplift_summary: pd.DataFrame | None = None,
    output_dir: str | Path | None = None,
) -> None:
    """Pre-aggregate metrics and save them to output_dir for fast dashboard rendering."""
    if output_dir is None:
        # Default to data/processed relative to repo root
        output_dir = Path(__file__).resolve().parent.parent / "data" / "processed"
    else:
        output_dir = Path(output_dir)

    output_dir.mkdir(parents=True, exist_ok=True)

    # 1. Funnel Summary, 2. Daily Trends, 3. Top Products, 4. Top Categories
    if events is not None:
        view_count = int((events["event"] == "view").sum())
        add_to_cart_count = int((events["event"] == "addtocart").sum())
        transaction_count = int((events["event"] == "transaction").sum())
        
        funnel_summary = pd.DataFrame({
            "stage": ["view", "add_to_cart", "transaction"],
            "count": [view_count, add_to_cart_count, transaction_count],
            "rate_vs_previous": [
                1.0,
                round(add_to_cart_count / view_count, 4) if view_count else 0.0,
                round(transaction_count / add_to_cart_count, 4) if add_to_cart_count else 0.0,
            ],
            "overall_rate": [
                1.0,
                round(add_to_cart_count / view_count, 4) if view_count else 0.0,
                round(transaction_count / view_count, 4) if view_count else 0.0,
            ]
        })
        funnel_summary.to_csv(output_dir / "dashboard_funnel_summary.csv", index=False)

        # 2. Daily Trends
        if "datetime" not in events.columns:
            if "timestamp" in events.columns:
                events = preprocess_events(events)
            else:
                events["datetime"] = pd.to_datetime(events["timestamp"], unit="ms")
                
        events["date"] = events["datetime"].dt.date
        daily_trends = (
            events.groupby(["date", "event"])
            .size()
            .unstack(fill_value=0)
            .reset_index()
        )
        for col in ["view", "addtocart", "transaction"]:
            if col not in daily_trends.columns:
                daily_trends[col] = 0
                
        daily_trends.to_csv(output_dir / "dashboard_daily_trends.csv", index=False)

        # 3. Top Products
        top_views = events[events["event"] == "view"].groupby("itemid").size().rename("views")
        top_carts = events[events["event"] == "addtocart"].groupby("itemid").size().rename("add_to_carts")
        top_txs = events[events["event"] == "transaction"].groupby("itemid").size().rename("transactions")

        top_products = (
            pd.DataFrame(index=events["itemid"].unique())
            .join(top_views, how="left")
            .join(top_carts, how="left")
            .join(top_txs, how="left")
            .fillna(0)
            .astype(int)
            .reset_index()
            .rename(columns={"index": "itemid"})
        )
        top_products["conversion_rate"] = (
            (top_products["transactions"] / top_products["views"])
            .fillna(0.0)
            .round(4)
        )
        top_products = top_products.sort_values(by="views", ascending=False).head(100)
        top_products.to_csv(output_dir / "dashboard_top_products.csv", index=False)

        # 4. Top Categories
        if item_category_map is not None:
            events_with_cat = events.merge(item_category_map[["itemid", "categoryid"]], on="itemid", how="left")
            events_with_cat = events_with_cat.dropna(subset=["categoryid"]).copy()
            events_with_cat["categoryid"] = events_with_cat["categoryid"].astype(int)

            cat_views = events_with_cat[events_with_cat["event"] == "view"].groupby("categoryid").size().rename("views")
            cat_carts = events_with_cat[events_with_cat["event"] == "addtocart"].groupby("categoryid").size().rename("add_to_carts")
            cat_txs = events_with_cat[events_with_cat["event"] == "transaction"].groupby("categoryid").size().rename("transactions")

            top_categories = (
                pd.DataFrame(index=events_with_cat["categoryid"].unique())
                .join(cat_views, how="left")
                .join(cat_carts, how="left")
                .join(cat_txs, how="left")
                .fillna(0)
                .astype(int)
                .reset_index()
                .rename(columns={"index": "categoryid"})
            )
            if category_tree is not None:
                top_categories = top_categories.merge(category_tree, on="categoryid", how="left")

            top_categories["conversion_rate"] = (
                (top_categories["transactions"] / top_categories["views"])
                .fillna(0.0)
                .round(4)
            )
            top_categories = top_categories.sort_values(by="views", ascending=False).head(50)
            top_categories.to_csv(output_dir / "dashboard_top_categories.csv", index=False)

    # 5. Recommendation Metrics Snapshot
    if metrics_df is not None:
        metrics_df.to_csv(output_dir / "dashboard_recommendation_metrics.csv", index=False)

    # 6. Uplift Campaign Summary
    if uplift_summary is not None:
        uplift_summary.to_csv(output_dir / "dashboard_uplift_summary.csv", index=False)
