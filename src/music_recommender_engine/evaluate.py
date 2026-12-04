import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np
import pandas as pd
from music_recommender_engine.recommender import HybridMusicRecommender


def leave_one_out_split(interactions_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    For each user with >= 2 positive interactions, holds out their strongest
    interaction as the ground-truth test item and keeps the rest for training.
    """
    df = interactions_df.copy()
    df["score"] = df.apply(HybridMusicRecommender.compute_implicit_score, axis=1)

    train_rows = []
    test_rows = []

    for user_id, group in df.groupby("user_id"):
        sorted_group = group.sort_values("score", ascending=False)
        if len(sorted_group) >= 2:
            test_rows.append(sorted_group.iloc[0])
            train_rows.append(sorted_group.iloc[1:])
        else:
            train_rows.append(sorted_group)

    train_df = pd.concat(train_rows, ignore_index=True).drop(columns=["score"])
    test_df = pd.DataFrame(test_rows).drop(columns=["score"]).reset_index(drop=True)
    return train_df, test_df


def evaluate_recommender(
    model: HybridMusicRecommender,
    test_df: pd.DataFrame,
    k: int = 3,
    baseline_popularity: bool = False,
) -> dict:
    """
    Computes Precision@K, Recall@K, and NDCG@K across held-out test interactions.
    """
    precisions = []
    recalls = []
    ndcgs = []

    # Precompute global popularity ranking if evaluating baseline
    if baseline_popularity:
        pop_scores = np.asarray(model.user_item_matrix.sum(axis=0)).ravel()
        pop_ranked_ids = [
            model.idx_to_track_id[idx] for idx in np.argsort(pop_scores)[::-1]
        ]

    for _, row in test_df.iterrows():
        user_id = row["user_id"]
        target_track = row["track_id"]

        if baseline_popularity:
            u_idx = model.user_id_to_idx.get(user_id)
            played = (
                {model.idx_to_track_id[i] for i in model.user_item_matrix[u_idx].indices}
                if u_idx is not None
                else set()
            )
            recs = [tid for tid in pop_ranked_ids if tid not in played][:k]
        else:
            rec_dicts = model.recommend(user_id=user_id, top_k=k, exclude_played=True)
            recs = [r["track_id"] for r in rec_dicts]

        hit = 1.0 if target_track in recs else 0.0
        precisions.append(hit / k)
        recalls.append(hit)  # Since 1 ground-truth item is held out per user

        if hit > 0:
            rank = recs.index(target_track) + 1  # 1-indexed position
            ndcgs.append(1.0 / np.log2(rank + 1))
        else:
            ndcgs.append(0.0)

    return {
        f"Precision@{k}": round(float(np.mean(precisions)), 4),
        f"Recall@{k}": round(float(np.mean(recalls)), 4),
        f"NDCG@{k}": round(float(np.mean(ndcgs)), 4),
    }


if __name__ == "__main__":
    tracks = pd.DataFrame(
        [
            {"track_id": "t1", "title": "Starboy", "artist": "The Weeknd", "genre": "R&B Pop", "tags": "dark synth night drive"},
            {"track_id": "t2", "title": "Blinding Lights", "artist": "The Weeknd", "genre": "Synthpop", "tags": "energetic 80s night"},
            {"track_id": "t3", "title": "After Hours", "artist": "The Weeknd", "genre": "R&B", "tags": "moody dark late night"},
            {"track_id": "t4", "title": "Levitating", "artist": "Dua Lipa", "genre": "Dance Pop", "tags": "upbeat disco party"},
            {"track_id": "t5", "title": "Don't Start Now", "artist": "Dua Lipa", "genre": "Nu-Disco Pop", "tags": "upbeat dance bass"},
            {"track_id": "t6", "title": "Believer", "artist": "Imagine Dragons", "genre": "Pop Rock", "tags": "workout energetic drums"},
        ]
    )

    interactions = pd.DataFrame(
        [
            {"user_id": "u1", "track_id": "t1", "play_count": 12, "avg_completion": 0.95, "repeat_count": 4, "skip_count": 0, "is_favorite": True},
            {"user_id": "u1", "track_id": "t3", "play_count": 9, "avg_completion": 0.90, "repeat_count": 2, "skip_count": 0, "is_favorite": True},
            {"user_id": "u2", "track_id": "t1", "play_count": 10, "avg_completion": 0.92, "repeat_count": 3, "skip_count": 0, "is_favorite": True},
            {"user_id": "u2", "track_id": "t2", "play_count": 8, "avg_completion": 0.88, "repeat_count": 1, "skip_count": 0, "is_favorite": False},
            {"user_id": "u3", "track_id": "t4", "play_count": 15, "avg_completion": 0.98, "repeat_count": 5, "skip_count": 0, "is_favorite": True},
            {"user_id": "u3", "track_id": "t5", "play_count": 11, "avg_completion": 0.91, "repeat_count": 2, "skip_count": 0, "is_favorite": True},
        ]
    )

    train_df, test_df = leave_one_out_split(interactions)
    model = HybridMusicRecommender(factors=8, iterations=20, alpha=0.5)
    model.fit(tracks, train_df)

    baseline_metrics = evaluate_recommender(model, test_df, k=2, baseline_popularity=True)
    hybrid_metrics = evaluate_recommender(model, test_df, k=2, baseline_popularity=False)

    print("Popularity Baseline:", baseline_metrics)
    print("Hybrid ALS+Content :", hybrid_metrics)