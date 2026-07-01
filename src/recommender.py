"""Recommender engines module.

Contains the PopularityRecommender and ItemToItemRecommender classes.
"""

from __future__ import annotations

from collections import defaultdict
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.neighbors import NearestNeighbors


class PopularityRecommender:
    """Popularity-based recommendation engine. Recommended items are those with
    the highest interaction score in the training set, excluding items the user has already seen.
    """

    def __init__(self, k: int = 10) -> None:
        self.k = k
        self.popular_item_list: list[int] = []
        self.user_seen_items: dict[int, set[int]] = {}

    def fit(self, train_interactions: pd.DataFrame) -> PopularityRecommender:
        """Fit the popular items list and build seen items dictionary for users."""
        popular_items = (
            train_interactions.groupby("itemid")["interaction_score"]
            .sum()
            .sort_values(ascending=False)
        )
        self.popular_item_list = popular_items.index.tolist()

        # Build seen dict
        self.user_seen_items = (
            train_interactions.groupby("visitorid")["itemid"]
            .apply(set)
            .to_dict()
        )
        return self

    def recommend(self, user_id: int, k: int | None = None) -> list[int]:
        """Generate top-K popular recommendations, excluding items the user has seen."""
        k = k or self.k
        seen = self.user_seen_items.get(user_id, set())
        recs = [it for it in self.popular_item_list if it not in seen]
        return recs[:k]


class ItemToItemRecommender:
    """Item-to-Item Collaborative Filtering recommendation engine using Cosine Similarity.
    Features popularity-based recommendations for cold-start users or fallback cases.
    """

    def __init__(self, top_n_popular: int = 3000, n_neighbors: int = 30, k: int = 10) -> None:
        self.top_n_popular = top_n_popular
        self.n_neighbors = n_neighbors
        self.k = k
        self.popular_item_list: list[int] = []
        self.user_seen_items: dict[int, set[int]] = {}
        self.item_neighbors: dict[int, list[int]] = {}

    def fit(self, train_interactions: pd.DataFrame) -> ItemToItemRecommender:
        """Find the popular items and fit nearest neighbors cosine similarity on top-N items."""
        # 1. Popularity-based baseline setup
        popular_items = (
            train_interactions.groupby("itemid")["interaction_score"]
            .sum()
            .sort_values(ascending=False)
        )
        self.popular_item_list = popular_items.index.tolist()

        self.user_seen_items = (
            train_interactions.groupby("visitorid")["itemid"]
            .apply(set)
            .to_dict()
        )

        # 2. Build item-to-item similarity matrix
        similarity_items = set(self.popular_item_list[:self.top_n_popular])
        train_filtered = train_interactions[train_interactions["itemid"].isin(similarity_items)].copy()

        if train_filtered.empty:
            return self

        user_ids = train_filtered["visitorid"].unique()
        item_ids = train_filtered["itemid"].unique()

        user_to_idx = {u: i for i, u in enumerate(user_ids)}
        item_to_idx = {it: i for i, it in enumerate(item_ids)}
        idx_to_item = {i: it for it, i in item_to_idx.items()}

        rows = train_filtered["visitorid"].map(user_to_idx).to_numpy()
        cols = train_filtered["itemid"].map(item_to_idx).to_numpy()
        vals = train_filtered["interaction_score"].to_numpy()

        user_item_matrix = csr_matrix((vals, (rows, cols)), shape=(len(user_ids), len(item_ids)))
        item_user_matrix = user_item_matrix.T

        # Run Nearest Neighbors
        nn_model = NearestNeighbors(
            metric="cosine", 
            algorithm="brute", 
            n_neighbors=min(self.n_neighbors, len(item_ids))
        )
        nn_model.fit(item_user_matrix)

        _, neighbor_indices = nn_model.kneighbors(item_user_matrix, return_distance=True)

        self.item_neighbors = {}
        for item_idx, neigh_idx in enumerate(neighbor_indices):
            base_item = idx_to_item[item_idx]
            neighbor_items = [idx_to_item[n] for n in neigh_idx[1:]]
            self.item_neighbors[base_item] = neighbor_items

        return self

    def recommend(self, user_id: int, k: int | None = None) -> list[int]:
        """Generate top-K item similarity-based recommendations, falling back to popularity as needed."""
        k = k or self.k
        seen = self.user_seen_items.get(user_id, set())

        # If user has no interaction history, recommend popular items (cold-start)
        if not seen:
            return self.popular_item_list[:k]

        # Calculate scores for candidate neighbors
        candidate_scores = defaultdict(float)
        for item in seen:
            for neigh in self.item_neighbors.get(item, []):
                if neigh not in seen:
                    candidate_scores[neigh] += 1.0

        # Fallback to popularity recommender if no similarity candidates exist
        if not candidate_scores:
            recs = [it for it in self.popular_item_list if it not in seen]
            return recs[:k]

        # Rank candidates
        ranked = sorted(candidate_scores.items(), key=lambda x: x[1], reverse=True)
        recs = [item for item, _ in ranked]

        # If we have less than K recommendations, fill in the rest using popular items
        if len(recs) < k:
            fallback = [it for it in self.popular_item_list if it not in seen and it not in recs]
            recs.extend(fallback)

        return recs[:k]
