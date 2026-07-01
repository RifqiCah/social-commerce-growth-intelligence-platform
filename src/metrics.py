"""Metrics module for recommendation system evaluation.

Includes precision, recall, and NDCG calculations, catalog coverage, category diversity,
and functions to run bootstrap evaluations and cold-start analyses.
"""

from __future__ import annotations

from typing import Callable, Any
import numpy as np
import pandas as pd


def precision_recall_ndcg_at_k(
    true_items: set[int] | list[int],
    predicted_items: list[int],
    k: int = 10,
) -> tuple[float, float, float]:
    """Calculate Precision@K, Recall@K, and NDCG@K for a single user."""
    pred_k = predicted_items[:k]
    if not pred_k or not true_items:
        return 0.0, 0.0, 0.0

    hits = [1 if item in true_items else 0 for item in pred_k]
    precision = np.sum(hits) / k
    recall = np.sum(hits) / len(true_items)

    dcg = np.sum([hit / np.log2(idx + 2) for idx, hit in enumerate(hits)])
    ideal_hits = [1] * min(len(true_items), k)
    idcg = np.sum([hit / np.log2(idx + 2) for idx, hit in enumerate(ideal_hits)])
    ndcg = dcg / idcg if idcg > 0 else 0.0

    return float(precision), float(recall), float(ndcg)


def calculate_coverage(
    all_recommendations: list[list[int]],
    catalog_items: set[int] | list[int],
) -> float:
    """Calculate the percentage of catalog items recommended at least once."""
    if not catalog_items:
        return 0.0
    catalog_set = set(catalog_items)
    recommended_set = set(item for recs in all_recommendations for item in recs)
    return len(recommended_set & catalog_set) / len(catalog_set)


def calculate_category_diversity(
    all_recommendations: list[list[int]],
    item_category_map: pd.DataFrame,
) -> float:
    """Calculate the average number of unique categories recommended per user."""
    if not all_recommendations or item_category_map is None or item_category_map.empty:
        return 0.0

    # Quick lookup mapping dict
    cat_dict = dict(zip(item_category_map["itemid"], item_category_map["categoryid"]))

    unique_cats_counts = []
    for recs in all_recommendations:
        cats = set(cat_dict[item] for item in recs if item in cat_dict)
        unique_cats_counts.append(len(cats))

    return float(np.mean(unique_cats_counts)) if unique_cats_counts else 0.0


def evaluate_recommender(
    recommend_fn: Callable[[int, int], list[int]],
    users: list[int],
    test_truth: pd.Series,
    train_interactions: pd.DataFrame,
    item_category_map: pd.DataFrame | None = None,
    k: int = 10,
    bootstrap_samples: int = 0,
) -> dict[str, Any]:
    """Evaluate a recommendation function on a set of users, with optional bootstrap CIs."""
    precisions, recalls, ndcgs = [], [], []
    all_recs = []

    for u in users:
        truth = test_truth.get(u, set())
        if not truth:
            continue
        recs = recommend_fn(u, k)
        all_recs.append(recs)

        p, r, n = precision_recall_ndcg_at_k(truth, recs, k)
        precisions.append(p)
        recalls.append(r)
        ndcgs.append(n)

    if not precisions:
        return {
            "users_evaluated": 0,
            "precision_at_k": 0.0,
            "recall_at_k": 0.0,
            "ndcg_at_k": 0.0,
            "coverage_at_k": 0.0,
            "diversity_at_k": 0.0,
        }

    # Catalog items are unique items in training interactions
    catalog_items = set(train_interactions["itemid"].unique())
    coverage = calculate_coverage(all_recs, catalog_items)

    diversity = 0.0
    if item_category_map is not None:
        diversity = calculate_category_diversity(all_recs, item_category_map)

    results = {
        "users_evaluated": len(precisions),
        "precision_at_k": float(np.mean(precisions)),
        "recall_at_k": float(np.mean(recalls)),
        "ndcg_at_k": float(np.mean(ndcgs)),
        "coverage_at_k": float(coverage),
        "diversity_at_k": float(diversity),
    }

    # Bootstrap for Confidence Intervals
    if bootstrap_samples > 0:
        rng = np.random.default_rng(42)
        n_users = len(precisions)
        boot_precisions, boot_recalls, boot_ndcgs = [], [], []

        for _ in range(bootstrap_samples):
            indices = rng.choice(n_users, size=n_users, replace=True)
            boot_precisions.append(np.mean([precisions[i] for i in indices]))
            boot_recalls.append(np.mean([recalls[i] for i in indices]))
            boot_ndcgs.append(np.mean([ndcgs[i] for i in indices]))

        results["precision_ci_lower"] = float(np.percentile(boot_precisions, 2.5))
        results["precision_ci_upper"] = float(np.percentile(boot_precisions, 97.5))
        results["recall_ci_lower"] = float(np.percentile(boot_recalls, 2.5))
        results["recall_ci_upper"] = float(np.percentile(boot_recalls, 97.5))
        results["ndcg_ci_lower"] = float(np.percentile(boot_ndcgs, 2.5))
        results["ndcg_ci_upper"] = float(np.percentile(boot_ndcgs, 97.5))

    return results


def evaluate_cold_start(
    recommend_fn: Callable[[int, int], list[int]],
    users: list[int],
    test_truth: pd.Series,
    train_interactions: pd.DataFrame,
    k: int = 10,
) -> dict[str, dict[str, Any]]:
    """Evaluate recommendation performance separately for Cold-start (<=2 train interactions) and Warm-start users."""
    train_counts = train_interactions.groupby("visitorid").size().to_dict()

    cold_users = []
    warm_users = []

    for u in users:
        count = train_counts.get(u, 0)
        if count <= 2:
            cold_users.append(u)
        else:
            warm_users.append(u)

    # Evaluate cold-start users
    cold_results = evaluate_recommender(
        recommend_fn, cold_users, test_truth, train_interactions, item_category_map=None, k=k, bootstrap_samples=0
    )

    # Evaluate warm-start users
    warm_results = evaluate_recommender(
        recommend_fn, warm_users, test_truth, train_interactions, item_category_map=None, k=k, bootstrap_samples=0
    )

    return {
        "cold_start": cold_results,
        "warm_start": warm_results,
    }
