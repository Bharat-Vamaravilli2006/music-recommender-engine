# Hybrid Implicit-Feedback Music Recommendation Engine & Entity Resolution API

An end-to-end machine learning recommendation backend built with **Python**, **Implicit ALS**, **Scikit-Learn**, **RapidFuzz**, and **FastAPI**. Designed for offline-first media players to resolve unstandardized local audio filenames into canonical track IDs and generate personalized playlists from implicit behavioral signals.

## Architecture
1. **Noisy Filename Entity Resolver (`entity_resolver.py`):** Regex pipeline + `RapidFuzz` (`WRatio`) matching unstandardized filenames (e.g., `04_The_Weeknd_-_Starboy_[320kbps].mp3`) against an 8,000-track canonical catalog.
2. **Implicit Behavioral Scoring (`recommender.py`):** Converts play counts, completion ratios, repeat loops, favorites, and early skip penalties into confidence weights.
3. **Hybrid Ranking Engine:** Blends **Alternating Least Squares (ALS)** collaborative filtering with **TF-IDF + Cosine Similarity** over genre and audio feature tags (`energy`, `danceability`, `valence`, `tempo`), supporting device-scoped candidate filtering (`local_track_ids`).
4. **Production REST API (`api.py`):** FastAPI service exposing `/resolve-track`, `/sync-interactions`, `/survey-vote`, `/trends`, and `/recommend`.

## Offline Evaluation Benchmark (8,000 Tracks, 103 Genres, Leave-One-Out Split)
* **Entity Resolution Top-1 Accuracy:** `82.33%` across noisy MP3/FLAC/M4A filenames
* **Ranking Performance (`K = 10`):**

| Model | Precision@10 | Recall@10 | NDCG@10 |
| :--- | :---: | :---: | :---: |
| Popularity Baseline | 0.0016 | 0.0160 | 0.0092 |
| **Hybrid ALS + TF-IDF** | **0.0280** | **0.2800** | **0.1891** |

## Quickstart
```bash
uv sync
uv run python -m music_recommender_engine.train_benchmark
uv run uvicorn music_recommender_engine.api:app --reload