"""Independent nearest-neighbor spaces for GLOBEM and College Experience."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import RobustScaler

from feature_config import FeatureSpec
from features import weekly_vector


@dataclass
class ReferenceIndex:
    source: str
    specs: tuple[FeatureSpec, ...]
    records: list[dict]
    scaler: RobustScaler
    scaled: np.ndarray
    neighbors: NearestNeighbors


def build_reference_index(
    source: str, records: list[dict], specs: tuple[FeatureSpec, ...], k: int
) -> ReferenceIndex:
    valid = []
    vectors = []
    seen_ids = set()
    for record in records:
        sample_id = record.get("sample_id")
        score = record.get("phq4_score")
        if not sample_id or not isinstance(score, (int, float)) or not np.isfinite(score):
            continue
        if not 0 <= score <= 12:
            raise ValueError(f"{source} PHQ-4 score outside 0–12: {sample_id}")
        vector = weekly_vector(record, specs, "reference")
        if vector is None:
            continue
        if sample_id in seen_ids:
            raise ValueError(f"Duplicate {source} sample ID: {sample_id}")
        seen_ids.add(sample_id)
        valid.append(record)
        vectors.append(vector)
    if len(valid) < max(k, 2):
        raise ValueError(
            f"{source} has {len(valid)} complete labeled weeks; "
            f"need at least {max(k, 2)}"
        )
    scaler = RobustScaler().fit(vectors)
    scaled = scaler.transform(vectors)
    neighbors = NearestNeighbors(n_neighbors=k, metric="euclidean").fit(scaled)
    return ReferenceIndex(source, specs, valid, scaler, scaled, neighbors)


def match_one(index: ReferenceIndex, record: dict) -> dict | None:
    vector = weekly_vector(record, index.specs, "lifesnaps")
    if vector is None:
        return None
    scaled = index.scaler.transform(vector.reshape(1, -1))
    distances, indices = index.neighbors.kneighbors(scaled)
    distances = distances[0]
    indices = indices[0]
    if np.any(distances == 0):
        weights = (distances == 0).astype(float)
    else:
        weights = 1.0 / distances
    weights /= weights.sum()

    neighbors = []
    for neighbor_index, distance, weight in zip(indices, distances, weights):
        reference = index.records[neighbor_index]
        neighbors.append(
            {
                "sample_id": reference["sample_id"],
                "subject_id": reference.get("subject_id", reference.get("participant_id")),
                "phq4_score": float(reference["phq4_score"]),
                "distance": float(distance),
                "weight": float(weight),
            }
        )
    estimate = sum(item["weight"] * item["phq4_score"] for item in neighbors)
    return {
        "estimate": float(estimate),
        "nearest_distance": float(distances[0]),
        "feature_means": dict(zip((spec.name for spec in index.specs), map(float, vector))),
        "neighbors": neighbors,
    }


def plot_feature_space(
    index: ReferenceIndex, selected: list[dict], path: Path
) -> list[float] | None:
    """Plot a PCA view; matching always uses the full scaled feature vector."""
    compatible = [
        weekly_vector(row, index.specs, "lifesnaps") for row in selected
    ]
    compatible = [vector for vector in compatible if vector is not None]
    if not compatible:
        return None
    selected_scaled = index.scaler.transform(np.stack(compatible))
    if index.scaled.shape[1] == 1:
        fig, ax = plt.subplots(figsize=(9, 6))
        ax.scatter(
            index.scaled[:, 0],
            [row["phq4_score"] for row in index.records],
            s=30, alpha=0.55, label=f"{index.source} reference (n={len(index.records)})",
        )
        ax.scatter(
            selected_scaled[:, 0], np.full(len(selected_scaled), -0.75),
            marker="*", s=110, c="#d62728", edgecolors="black", linewidths=0.4,
            label=f"LifeSnaps matched (n={len(selected_scaled)})",
        )
        ax.set_xlabel(f"{index.specs[0].name} (scaled using {index.source})")
        ax.set_ylabel("Observed reference PHQ-4; LifeSnaps locations below zero")
        ax.set_title(f"{index.source} and LifeSnaps shared sleep duration")
        ax.set_ylim(-1.5, 12.5)
        ax.legend(loc="upper right")
        ax.grid(alpha=0.2)
        fig.tight_layout()
        fig.savefig(path, dpi=180)
        plt.close(fig)
        return [1.0]
    pca = PCA(n_components=2).fit(index.scaled)
    reference_xy = pca.transform(index.scaled)
    selected_xy = pca.transform(selected_scaled)

    fig, ax = plt.subplots(figsize=(9, 7))
    points = ax.scatter(
        reference_xy[:, 0], reference_xy[:, 1],
        c=[row["phq4_score"] for row in index.records],
        cmap="viridis", vmin=0, vmax=12, s=27, alpha=0.65,
        label=f"{index.source} reference (n={len(index.records)})",
    )
    ax.scatter(
        selected_xy[:, 0], selected_xy[:, 1],
        marker="*", s=150, c="#d62728", edgecolors="black", linewidths=0.45,
        label=f"LifeSnaps matched (n={len(selected_scaled)})",
    )
    fig.colorbar(points, ax=ax, label=f"Observed {index.source} PHQ-4")
    ax.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]:.1%} variance)")
    ax.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]:.1%} variance)")
    ax.set_title(f"{index.source} and LifeSnaps shared weekly features")
    all_x = np.concatenate((reference_xy[:, 0], selected_xy[:, 0]))
    lower, upper = np.quantile(all_x, [0.01, 0.99])
    margin = (upper - lower) * 0.05
    if margin > 0:
        ax.set_xlim(lower - margin, upper + margin)
    ax.text(
        0.01, 0.01, "PC1 view clips the most extreme 1% on each side",
        transform=ax.transAxes, fontsize=9, color="#555555", va="bottom",
    )
    ax.legend(loc="best")
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)
    return list(map(float, pca.explained_variance_ratio_))
