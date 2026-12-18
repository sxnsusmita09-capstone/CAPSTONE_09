import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error

SEED = 42
TOP_K = 10
MIN_OVERLAP = 2

REPORTS = Path("reports")
REPORTS.mkdir(exist_ok=True)


def split_interactions(data):

    rng = np.random.default_rng(SEED)

    train_parts = []
    test_parts = []

    for _, group in data.groupby("user_id"):

        indices = rng.permutation(len(group))

        if len(group) < 2:
            train_parts.append(group)
            continue

        n_test = max(1, int(len(group) * 0.2))
        n_test = min(n_test, len(group) - 1)

        test_parts.append(
            group.iloc[indices[:n_test]]
        )

        train_parts.append(
            group.iloc[indices[n_test:]]
        )

    return (
        pd.concat(train_parts, ignore_index=True),
        pd.concat(test_parts, ignore_index=True)
    )


class ItemRecommender:

    def fit(self, train):

        self.global_mean = float(
            train.rating.mean()
        )

        self.matrix = train.pivot(
            index="user_id",
            columns="restaurant_id",
            values="rating"
        )

        self.user_means = self.matrix.mean(axis=1)

        self.item_means = self.matrix.mean(axis=0)

        centered = self.matrix.sub(
            self.user_means, axis=0
        )

        values = centered.fillna(0).to_numpy()

        observed = (
            self.matrix.notna()
            .astype(int).to_numpy()
        )

        overlap = observed.T @ observed

        numerator = values.T @ values

        squared = values ** 2

        pairwise_norm = squared.T @ observed

        denominator = np.sqrt(
            pairwise_norm * pairwise_norm.T
        )

        similarity = np.divide(
            numerator,
            denominator,
            out=np.zeros_like(numerator),
            where=denominator > 0
        )

        similarity[overlap < MIN_OVERLAP] = 0

        np.fill_diagonal(similarity, 0)

        similarity = np.clip(
            similarity, -1, 1
        )

        self.similarity = pd.DataFrame(
            similarity,
            index=self.matrix.columns,
            columns=self.matrix.columns
        )

        self.fallback_count = 0

        return self

    def predict(self, user, item):

        if user not in self.matrix.index:

            self.fallback_count += 1

            return float(
                self.item_means.get(
                    item, self.global_mean
                )
            )

        user_mean = float(
            self.user_means.loc[user]
        )

        if item not in self.similarity.index:

            self.fallback_count += 1
            return user_mean

        rated = self.matrix.loc[user].dropna()

        similarities = (
            self.similarity.loc[item, rated.index]
        )

        neighbors = pd.DataFrame({
            "similarity": similarities,
            "rating": rated
        }).reset_index()

        neighbors = neighbors[
            neighbors.similarity > 0
        ]

        neighbors = neighbors.sort_values(
            ["similarity", "restaurant_id"],
            ascending=[False, True]
        ).head(TOP_K)

        if neighbors.empty:

            self.fallback_count += 1
            return user_mean

        weights = neighbors.similarity.to_numpy()

        deviations = (
            neighbors.rating.to_numpy()
            - user_mean
        )

        prediction = user_mean + (
            np.dot(weights, deviations)
            / np.abs(weights).sum()
        )

        return float(
            np.clip(prediction, 1, 5)
        )

    def recommend(self, user, n=5):

        rated = set(
            self.matrix.loc[user].dropna().index
        )

        candidates = [
            item
            for item in self.matrix.columns
            if item not in rated
        ]

        predictions = [
            (item, self.predict(user, item))
            for item in candidates
        ]

        predictions.sort(
            key=lambda pair: (-pair[1], pair[0])
        )

        return predictions[:n]


def main():

    interactions = pd.read_csv(
        "data/interactions.csv"
    )

    restaurants = pd.read_csv(
        "data/restaurants.csv"
    )

    original_count = len(interactions)

    interactions = (
        interactions.groupby(
            ["user_id", "restaurant_id"],
            as_index=False
        ).rating.mean()
    )

    assert interactions.rating.between(1, 5).all()

    train, test = split_interactions(
        interactions
    )

    train_pairs = set(
        zip(train.user_id, train.restaurant_id)
    )

    test_pairs = set(
        zip(test.user_id, test.restaurant_id)
    )

    assert train_pairs.isdisjoint(test_pairs)

    model = ItemRecommender().fit(train)

    assert np.allclose(
        model.similarity.to_numpy(),
        model.similarity.to_numpy().T
    )

    predictions = np.array([
        model.predict(row.user_id, row.restaurant_id)
        for row in test.itertuples()
    ])

    fallback_count = model.fallback_count

    baseline = np.full(
        len(test), model.global_mean
    )

    baseline_rmse = float(
        np.sqrt(
            mean_squared_error(
                test.rating, baseline
            )
        )
    )

    recommender_rmse = float(
        np.sqrt(
            mean_squared_error(
                test.rating, predictions
            )
        )
    )

    improvement = (
        (baseline_rmse - recommender_rmse)
        / baseline_rmse * 100
    )

    evaluation = test.copy()

    evaluation["predicted_rating"] = predictions

    evaluation["global_mean_prediction"] = baseline

    evaluation.to_csv(
        REPORTS / "recommender_test_predictions.csv",
        index=False
    )

    comparison = pd.DataFrame([
        {
            "model": "Global mean",
            "rmse": baseline_rmse
        },
        {
            "model": "Item-based collaborative filtering",
            "rmse": recommender_rmse
        }
    ])

    comparison.to_csv(
        REPORTS / "recommender_model_comparison.csv",
        index=False
    )

    model.similarity.to_csv(
        REPORTS / "recommender_item_similarity.csv"
    )

    # Refit on all available interactions for
    # demonstration recommendations after evaluation.

    final_model = ItemRecommender().fit(
        interactions
    )

    eligible_users = [
        user
        for user in final_model.matrix.index
        if final_model.matrix.loc[user].isna().sum() >= 5
    ]

    selected_users = eligible_users[:5]

    assert len(selected_users) == 5

    recommendations = []

    for user in selected_users:

        rated = set(
            final_model.matrix.loc[user]
            .dropna().index
        )

        top5 = final_model.recommend(user)

        assert len(top5) == 5

        assert all(
            item not in rated
            for item, _ in top5
        )

        for rank, (item, score) in enumerate(
            top5, start=1
        ):

            recommendations.append({
                "user_id": int(user),
                "rank": rank,
                "restaurant_id": int(item),
                "predicted_rating": score
            })

    recommendations = pd.DataFrame(
        recommendations
    )

    recommendations = recommendations.merge(
        restaurants,
        on="restaurant_id",
        how="left"
    )

    recommendations.to_csv(
        REPORTS / "recommender_top5.csv",
        index=False
    )

    summary = {
        "original_interactions": original_count,
        "unique_user_item_pairs": len(interactions),
        "users": int(interactions.user_id.nunique()),
        "restaurants": int(
            interactions.restaurant_id.nunique()
        ),
        "training_interactions": len(train),
        "test_interactions": len(test),
        "global_mean_rating": model.global_mean,
        "baseline_rmse": baseline_rmse,
        "recommender_rmse": recommender_rmse,
        "rmse_improvement_pct": improvement,
        "beats_global_mean": bool(
            recommender_rmse < baseline_rmse
        ),
        "maximum_neighbors": TOP_K,
        "minimum_common_users": MIN_OVERLAP,
        "positive_similarity_only": True,
        "test_fallback_count": fallback_count,
        "test_fallback_pct": float(
            fallback_count / len(test) * 100
        ),
        "recommendation_users": [
            int(user) for user in selected_users
        ],
        "recommendations_generated": len(
            recommendations
        ),
        "train_test_overlap": False,
        "previously_rated_items_excluded": True,
        "random_seed": SEED
    }

    (
        REPORTS / "recommender_summary.json"
    ).write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8"
    )

    print("\n--- MODEL COMPARISON ---")
    print(comparison.to_string(index=False))

    print("\n--- TOP-5 RECOMMENDATIONS ---")
    print(recommendations.to_string(index=False))

    print("\n--- FINAL SUMMARY ---")
    print(json.dumps(summary, indent=2))

    print("\nRECOMMENDATION SYSTEM COMPLETED")


if __name__ == "__main__":
    main()
