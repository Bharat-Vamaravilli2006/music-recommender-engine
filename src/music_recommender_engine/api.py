import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

from collections import Counter
from pathlib import Path
import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field

from music_recommender_engine.entity_resolver import TrackEntityResolver
from music_recommender_engine.recommender import HybridMusicRecommender

app = FastAPI(
    title="Hybrid Music Recommender & Entity Resolution API",
    description="Implicit-feedback ALS + TF-IDF recommendation engine and noisy filename resolver.",
    version="1.0.0",
)

MODEL_PATH = Path("models/hybrid_recommender.joblib")

if MODEL_PATH.exists():
    artifact = joblib.load(MODEL_PATH)
    recommender: HybridMusicRecommender = artifact["recommender"]
    tracks_df: pd.DataFrame = artifact["catalog_df"]
    interactions_df: pd.DataFrame = artifact["interactions_df"]
    catalog_records = tracks_df[["track_id", "title", "artist"]].to_dict(orient="records")
    resolver = TrackEntityResolver(catalog_records)
    # Seed initial trends from top popular catalog tracks
    top_seed_ids = tracks_df.head(10)["track_id"].tolist()
    survey_votes: Counter = Counter({tid: (15 - idx) for idx, tid in enumerate(top_seed_ids)})
else:
    INITIAL_TRACKS = [
        {"track_id": "t1", "title": "Starboy", "artist": "The Weeknd", "genre": "R&B Pop", "tags": "dark synth night drive"},
        {"track_id": "t2", "title": "Blinding Lights", "artist": "The Weeknd", "genre": "Synthpop", "tags": "energetic 80s night"},
        {"track_id": "t3", "title": "After Hours", "artist": "The Weeknd", "genre": "R&B", "tags": "moody dark late night"},
    ]
    INITIAL_INTERACTIONS = [
        {"user_id": "u1", "track_id": "t1", "play_count": 12, "avg_completion": 0.95, "repeat_count": 4, "skip_count": 0, "is_favorite": True},
        {"user_id": "u2", "track_id": "t3", "play_count": 10, "avg_completion": 0.92, "repeat_count": 3, "skip_count": 0, "is_favorite": True},
    ]
    tracks_df = pd.DataFrame(INITIAL_TRACKS)
    interactions_df = pd.DataFrame(INITIAL_INTERACTIONS)
    survey_votes = Counter({"t1": 5, "t3": 3})
    resolver = TrackEntityResolver(INITIAL_TRACKS)
    recommender = HybridMusicRecommender(factors=8, iterations=20, alpha=0.6)
    recommender.fit(tracks_df, interactions_df)


class ResolveRequest(BaseModel):
    filenames: list[str] = Field(
        ...,
        example=["04_The_Weeknd_-_Starboy_(Official_Video)_[320kbps].mp3", "blinding lights weeknd.m4a"],
    )
    threshold: int = Field(default=70, ge=0, le=100)


class InteractionItem(BaseModel):
    user_id: str
    track_id: str
    play_count: int = Field(ge=0)
    avg_completion: float = Field(ge=0.0, le=1.0)
    repeat_count: int = Field(default=0, ge=0)
    skip_count: int = Field(default=0, ge=0)
    is_favorite: bool = False


class SyncRequest(BaseModel):
    interactions: list[InteractionItem]


class SurveyVoteRequest(BaseModel):
    user_id: str
    recommended_track_ids: list[str]


class RecommendRequest(BaseModel):
    user_id: str = Field(..., example="user_0001")
    top_k: int = Field(default=5, ge=1, le=25)
    exclude_played: bool = True
    local_track_ids: list[str] | None = Field(
        default=None,
        description="Optional list of track IDs stored offline on the user's device.",
    )


@app.get("/health")
def health_check():
    return {
        "status": "ok",
        "model_loaded": MODEL_PATH.exists(),
        "catalog_size": len(tracks_df),
        "total_users": int(interactions_df["user_id"].nunique()),
        "total_interactions": len(interactions_df),
    }


@app.post("/resolve-track")
def resolve_tracks(payload: ResolveRequest):
    resolved = [resolver.resolve(fname, threshold=payload.threshold) for fname in payload.filenames]
    return {"results": resolved}


@app.post("/sync-interactions")
def sync_interactions(payload: SyncRequest):
    global interactions_df
    new_rows = pd.DataFrame([item.model_dump() for item in payload.interactions])
    interactions_df = pd.concat([interactions_df, new_rows], ignore_index=True)
    interactions_df = (
        interactions_df.groupby(["user_id", "track_id"], as_index=False)
        .agg(
            {
                "play_count": "sum",
                "avg_completion": "mean",
                "repeat_count": "sum",
                "skip_count": "sum",
                "is_favorite": "max",
            }
        )
    )
    recommender.fit(tracks_df, interactions_df)
    return {"status": "synced_and_retrained", "total_interactions": len(interactions_df)}


@app.post("/survey-vote")
def submit_survey_vote(payload: SurveyVoteRequest):
    valid_ids = set(tracks_df["track_id"])
    counted = []
    for tid in payload.recommended_track_ids:
        if tid in valid_ids:
            survey_votes[tid] += 1
            counted.append(tid)
    return {"status": "recorded", "counted_track_ids": counted}


@app.get("/trends")
def get_trends(top_k: int = 10):
    track_lookup = tracks_df.set_index("track_id").to_dict(orient="index")
    trends = []
    for tid, votes in survey_votes.most_common(top_k):
        info = track_lookup.get(tid, {})
        trends.append(
            {
                "track_id": tid,
                "title": info.get("title"),
                "artist": info.get("artist"),
                "genre": info.get("genre"),
                "community_votes": votes,
            }
        )
    return {"trends": trends}


@app.post("/recommend")
def get_recommendations(payload: RecommendRequest):
    recs = recommender.recommend(
        user_id=payload.user_id,
        top_k=payload.top_k,
        exclude_played=payload.exclude_played,
        candidate_track_ids=payload.local_track_ids,
    )
    return {"user_id": payload.user_id, "recommendations": recs}