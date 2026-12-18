import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist, pdist
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score

SEED = 42

FEATURES = [
    "monthly_orders",
    "avg_order_value_inr",
    "promo_share",
    "late_night_share"
]

REPORTS = Path("reports")
REPORTS.mkdir(exist_ok=True)


def dunn_index(X, labels):
    """
    Dunn index = minimum inter-cluster distance
    divided by maximum intra-cluster diameter.
    """
    clusters = [
        X[labels == k]
        for k in np.unique(labels)
    ]

    diameters = [
        pdist(cluster).max()
        if len(cluster) > 1 else 0.0
        for cluster in clusters
    ]

    max_diameter = max(diameters)

    min_separation = min(
        cdist(clusters[i], clusters[j]).min()
        for i in range(len(clusters))
        for j in range(i + 1, len(clusters))
    )

    if max_diameter == 0:
        return 0.0

    return float(min_separation / max_diameter)


def main():

    customers = pd.read_csv("data/customers.csv")

    assert customers.customer_id.is_unique
    assert customers[FEATURES].notna().all().all()

    print("Customer records:", len(customers))
    print("Clustering features:", FEATURES)

    scaler = StandardScaler()

    X = scaler.fit_transform(
        customers[FEATURES]
    )

    results = []
    models = {}

    print("\n--- K-MEANS COMPARISON ---")

    for k in range(2, 8):

        model = KMeans(
            n_clusters=k,
            random_state=SEED,
            n_init=20
        )

        labels = model.fit_predict(X)

        manual_wcss = sum(
            np.sum(
                (X[labels == i]
                 - model.cluster_centers_[i]) ** 2
            )
            for i in range(k)
        )

        assert np.isclose(
            manual_wcss,
            model.inertia_
        )

        dunn = dunn_index(X, labels)
        silhouette = silhouette_score(X, labels)

        results.append({
            "k": k,
            "wcss": float(manual_wcss),
            "dunn_index": dunn,
            "silhouette_score": float(silhouette)
        })

        models[k] = model

        print(
            f"K={k} | "
            f"WCSS={manual_wcss:.4f} | "
            f"Dunn={dunn:.6f} | "
            f"Silhouette={silhouette:.6f}"
        )

    comparison = pd.DataFrame(results)

    comparison.to_csv(
        REPORTS / "customer_kmeans_comparison.csv",
        index=False
    )

    best_k = int(
        comparison.loc[
            comparison.dunn_index.idxmax(), "k"
        ]
    )

    model = models[best_k]

    customers["segment"] = model.labels_

    print("\nSelected K:", best_k)
    print("Selection criterion: Maximum Dunn index")

    profiles = (
        customers.groupby("segment")[FEATURES]
        .mean()
    )

    profiles["customer_count"] = (
        customers.groupby("segment").size()
    )

    profiles["customer_share_pct"] = (
        profiles["customer_count"]
        / len(customers) * 100
    )

    global_means = customers[FEATURES].mean()
    global_std = customers[FEATURES].std(ddof=0)

    descriptions = {
        "monthly_orders": (
            "Frequent diners",
            "Offer loyalty rewards and subscriptions."
        ),
        "avg_order_value_inr": (
            "Premium spenders",
            "Recommend premium restaurants and bundles."
        ),
        "promo_share": (
            "Promotion seekers",
            "Offer targeted discounts with margin controls."
        ),
        "late_night_share": (
            "Late-night diners",
            "Recommend available late-night restaurants."
        )
    }

    names = []
    actions = []

    for segment, row in profiles.iterrows():

        standardized_profile = (
            row[FEATURES] - global_means
        ) / global_std

        if standardized_profile.max() <= 0:

            name = "Low-engagement customers"
            action = (
                "Test personalized reactivation offers."
            )

        else:

            dominant = standardized_profile.idxmax()
            name, action = descriptions[dominant]

        names.append(
            f"{name} - Segment {segment}"
        )

        actions.append(action)

    profiles["segment_name"] = names
    profiles["business_action"] = actions

    profiles.to_csv(
        REPORTS / "customer_segment_profiles.csv"
    )

    customers["segment_name"] = (
        customers["segment"].map(
            profiles["segment_name"]
        )
    )

    customers.to_csv(
        REPORTS / "customer_segment_assignments.csv",
        index=False
    )

    city_profiles = pd.crosstab(
        customers["segment"],
        customers["city"]
    )

    city_profiles.to_csv(
        REPORTS / "customer_segment_city_profiles.csv"
    )

    pca = PCA(n_components=2)

    coordinates = pca.fit_transform(X)

    centroids = pca.transform(
        model.cluster_centers_
    )

    centroid_df = pd.DataFrame(
        centroids,
        columns=["PC1", "PC2"]
    )

    centroid_df["segment"] = np.arange(best_k)

    centroid_df.to_csv(
        REPORTS / "customer_pca_centroids.csv",
        index=False
    )

    pd.DataFrame({
        "customer_id": customers.customer_id,
        "segment": customers.segment,
        "PC1": coordinates[:, 0],
        "PC2": coordinates[:, 1]
    }).to_csv(
        REPORTS / "customer_pca_coordinates.csv",
        index=False
    )

    pd.DataFrame(
        pca.components_.T,
        index=FEATURES,
        columns=["PC1", "PC2"]
    ).to_csv(
        REPORTS / "customer_pca_loadings.csv"
    )

    summary = {
        "customer_count": len(customers),
        "features": FEATURES,
        "random_seed": SEED,
        "tested_k": list(range(2, 8)),
        "selected_k": best_k,
        "selection_criterion": "Maximum Dunn index",
        "selected_dunn_index": float(
            comparison.dunn_index.max()
        ),
        "pc1_explained_variance_pct": float(
            pca.explained_variance_ratio_[0] * 100
        ),
        "pc2_explained_variance_pct": float(
            pca.explained_variance_ratio_[1] * 100
        ),
        "combined_explained_variance_pct": float(
            pca.explained_variance_ratio_.sum() * 100
        ),
        "manual_wcss_verified": True
    }

    (
        REPORTS / "customer_segmentation_summary.json"
    ).write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8"
    )

    print("\n--- CUSTOMER PROFILES ---")
    print(profiles.round(4).to_string())

    print("\n--- PCA CENTROIDS ---")
    print(centroid_df.round(6).to_string(index=False))

    print("\n--- FINAL SUMMARY ---")
    print(json.dumps(summary, indent=2))

    print("\nCUSTOMER SEGMENTATION COMPLETED")


if __name__ == "__main__":
    main()
