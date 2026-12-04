import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import random
import joblib
import numpy as np
import pandas as pd

from music_recommender_engine.entity_resolver import TrackEntityResolver
from music_recommender_engine.recommender import HybridMusicRecommender
from music_recommender_engine.evaluate import leave_one_out_split, evaluate_recommender


def build_audio_tags(df: pd.DataFrame) -> pd.Series:
    """Converts continuous Spotify audio features into semantic text tokens for TF-IDF."""
    energy_tag = np.where(df["energy"] > 0.7, "high_energy intense", np.where(df["energy"] < 0.35, "chill calm ambient", "moderate_energy"))
    dance_tag = np.where(df["danceability"] > 0.7, "danceable groovy club", "non_dance")
    mood_tag = np.where(df["valence"] > 0.65, "happy upbeat positive", np.where(df["valence"] < 0.3, "sad dark moody", "neutral_mood"))
    tempo_tag = np.where(df["tempo"] > 130, "fast_tempo", np.where(df["tempo"] < 90, "slow_tempo", "mid_tempo"))
    return pd.Series(energy_tag) + " " + dance_tag + " " + mood_tag + " " + tempo_tag


def load_and_prepare_catalog(csv_path: str, max_tracks: int = 10000) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    df = df.dropna(subset=["track_id", "track_name", "artists", "track_genre"])
    # Keep most popular unique (track_name, artists) pairs so laptop RAM stays fast
    df = df.sort_values("popularity", ascending=False).drop_duplicates(subset=["track_name", "artists"])
    df = df.head(max_tracks).reset_index(drop=True)

    catalog = pd.DataFrame({
        "track_id": df["track_id"].astype(str),
        "title": df["track_name"].astype(str),
        "artist": df["artists"].str.replace(";", ", ", regex=False).astype(str),
        "genre": df["track_genre"].astype(str),
        "tags": build_audio_tags(df),
        "popularity": df["popularity"].astype(int),
    })
    return catalog


def benchmark_entity_resolver(catalog_df: pd.DataFrame, sample_size: int = 300) -> float:
    sample = catalog_df.sample(n=min(sample_size, len(catalog_df)), random_state=42)
    records = sample[["track_id", "title", "artist"]].to_dict(orient="records")
    resolver = TrackEntityResolver(records)

    noise_templates = [
        "{num:02d}_{artist}_-_{title}_(Official_Video)_[320kbps].mp3",
        "{title} - {artist} [Lyrics].m4a",
        "{num:02d}. {artist} {title} (Audio).flac",
    ]

    correct = 0
    for idx, row in enumerate(records):
        tpl = noise_templates[idx % len(noise_templates)]
        noisy_name = tpl.format(
            num=(idx % 20) + 1,
            artist=row["artist"].split(",")[0].replace(" ", "_"),
            title=row["title"].replace(" ", "_"),
        )
        res = resolver.resolve(noisy_name, threshold=70)
        if res and res["matched_track"]["track_id"] == row["track_id"]:
            correct += 1

    return round((correct / len(records)) * 100, 2)


def generate_realistic_interactions(catalog_df: pd.DataFrame, num_users: int = 250) -> pd.DataFrame:
    """Simulates realistic user listening cohorts with genre preferences, replays, and skips."""
    rng = np.random.default_rng(42)
    genres = catalog_df["genre"].unique()
    genre_groups = {g: grp["track_id"].tolist() for g, grp in catalog_df.groupby("genre")}

    rows = []
    for u in range(num_users):
        user_id = f"user_{u:04d}"
        fav_genres = rng.choice(genres, size=min(3, len(genres)), replace=False)

        # Positive interactions in preferred genres
        for g in fav_genres:
            candidates = genre_groups[g]
            picked = rng.choice(candidates, size=min(8, len(candidates)), replace=False)
            for tid in picked:
                plays = int(rng.integers(3, 25))
                rows.append({
                    "user_id": user_id,
                    "track_id": tid,
                    "play_count": plays,
                    "avg_completion": round(float(rng.uniform(0.75, 1.0)), 2),
                    "repeat_count": int(rng.integers(0, max(1, plays // 3))),
                    "skip_count": int(rng.integers(0, 2)),
                    "is_favorite": bool(rng.random() > 0.65),
                })

        # Negative interactions (early skips) on random off-genre tracks
        other_genre = rng.choice([g for g in genres if g not in fav_genres])
        skipped_tracks = rng.choice(genre_groups[other_genre], size=min(3, len(genre_groups[other_genre])), replace=False)
        for tid in skipped_tracks:
            rows.append({
                "user_id": user_id,
                "track_id": tid,
                "play_count": int(rng.integers(1, 3)),
                "avg_completion": round(float(rng.uniform(0.05, 0.25)), 2),
                "repeat_count": 0,
                "skip_count": int(rng.integers(1, 4)),
                "is_favorite": False,
            })

    return pd.DataFrame(rows).drop_duplicates(subset=["user_id", "track_id"])


if __name__ == "__main__":
    print("1. Loading and cleaning Spotify catalog...")
    catalog_df = load_and_prepare_catalog("data/spotify_tracks.csv", max_tracks=8000)
    print(f"   Loaded {len(catalog_df)} deduplicated tracks across {catalog_df['genre'].nunique()} genres.")

    print("2. Benchmarking TrackEntityResolver on noisy filenames...")
    resolver_acc = benchmark_entity_resolver(catalog_df, sample_size=300)
    print(f"   Entity Resolution Top-1 Accuracy: {resolver_acc}%")

    print("3. Generating implicit-feedback user interactions & splitting train/test...")
    interactions_df = generate_realistic_interactions(catalog_df, num_users=250)
    train_df, test_df = leave_one_out_split(interactions_df)
    print(f"   Train interactions: {len(train_df)} | Held-out test users: {len(test_df)}")

    print("4. Training Hybrid ALS + TF-IDF Recommender & evaluating...")
    model = HybridMusicRecommender(factors=32, regularization=0.05, iterations=15, alpha=0.55)
    model.fit(catalog_df, train_df)

    baseline = evaluate_recommender(model, test_df, k=10, baseline_popularity=True)
    hybrid = evaluate_recommender(model, test_df, k=10, baseline_popularity=False)

    print("\n--- Offline Ranking Benchmark (K=10) ---")
    print("Popularity Baseline :", baseline)
    print("Hybrid ALS + TF-IDF :", hybrid)

    # Retrain on full interactions and serialize model artifact for FastAPI
    model.fit(catalog_df, interactions_df)
    os.makedirs("models", exist_ok=True)
    joblib.dump(
        {"recommender": model, "catalog_df": catalog_df, "interactions_df": interactions_df},
        "models/hybrid_recommender.joblib",
    )
    print("\n5. Saved trained model artifact to models/hybrid_recommender.joblib")