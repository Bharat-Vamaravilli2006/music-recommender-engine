import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from implicit.als import AlternatingLeastSquares


class HybridMusicRecommender:
    def __init__(
        self,
        factors: int = 32,
        regularization: float = 0.05,
        iterations: int = 15,
        alpha: float = 0.65,
    ):
        """
        alpha: weight given to Collaborative Filtering (0.0 to 1.0).
               (1 - alpha) is given to Content-Based Similarity.
        """
        self.alpha = alpha
        self.als_model = AlternatingLeastSquares(
            factors=factors,
            regularization=regularization,
            iterations=iterations,
            random_state=42,
        )
        self.tfidf = TfidfVectorizer(stop_words="english")
        self.tracks_df: pd.DataFrame | None = None
        self.user_id_to_idx: dict[str, int] = {}
        self.idx_to_user_id: dict[int, str] = {}
        self.track_id_to_idx: dict[str, int] = {}
        self.idx_to_track_id: dict[int, str] = {}
        self.user_item_matrix: csr_matrix | None = None
        self.content_sim_matrix: np.ndarray | None = None

    @staticmethod
    def compute_implicit_score(row: pd.Series) -> float:
        """
        Converts behavioral telemetry into a positive implicit confidence score.
        """
        score = (
            1.0 * row["play_count"] * row["avg_completion"]
            + 2.5 * row["repeat_count"]
            + 3.0 * int(row["is_favorite"])
            - 1.5 * row["skip_count"]
        )
        return max(0.1, float(score))

    def fit(self, tracks_df: pd.DataFrame, interactions_df: pd.DataFrame) -> None:
        """
        tracks_df columns: ['track_id', 'title', 'artist', 'genre', 'tags']
        interactions_df columns: ['user_id', 'track_id', 'play_count',
                                  'avg_completion', 'repeat_count', 'skip_count', 'is_favorite']
        """
        self.tracks_df = tracks_df.reset_index(drop=True).copy()

        # 1. Build ID <-> Index mappings
        unique_users = sorted(interactions_df["user_id"].unique())
        self.user_id_to_idx = {u: i for i, u in enumerate(unique_users)}
        self.idx_to_user_id = {i: u for u, i in self.user_id_to_idx.items()}

        self.track_id_to_idx = {
            tid: i for i, tid in enumerate(self.tracks_df["track_id"])
        }
        self.idx_to_track_id = {i: tid for tid, i in self.track_id_to_idx.items()}

        # 2. Fit Content-Based TF-IDF similarity matrix on track metadata
        metadata_corpus = (
            self.tracks_df["artist"].fillna("")
            + " "
            + self.tracks_df["genre"].fillna("")
            + " "
            + self.tracks_df["tags"].fillna("")
        )
        tfidf_matrix = self.tfidf.fit_transform(metadata_corpus)
        self.content_sim_matrix = cosine_similarity(tfidf_matrix)

        # 3. Compute implicit confidence weights and build sparse user-item matrix
        valid_interactions = interactions_df[
            interactions_df["track_id"].isin(self.track_id_to_idx)
        ].copy()
        valid_interactions["confidence"] = valid_interactions.apply(
            self.compute_implicit_score, axis=1
        )

        rows = valid_interactions["user_id"].map(self.user_id_to_idx).values
        cols = valid_interactions["track_id"].map(self.track_id_to_idx).values
        vals = valid_interactions["confidence"].values.astype(np.float32)

        self.user_item_matrix = csr_matrix(
            (vals, (rows, cols)),
            shape=(len(unique_users), len(self.tracks_df)),
        )

        # 4. Train Implicit ALS Collaborative Filtering model
        self.als_model.fit(self.user_item_matrix, show_progress=False)

    @staticmethod
    def _min_max_normalize(scores: np.ndarray) -> np.ndarray:
        min_v, max_v = scores.min(), scores.max()
        if max_v - min_v < 1e-8:
            return np.zeros_like(scores)
        return (scores - min_v) / (max_v - min_v)

    def recommend(
        self,
        user_id: str,
        top_k: int = 5,
        exclude_played: bool = True,
        candidate_track_ids: list[str] | None = None,
    ) -> list[dict]:
        """
        Generates top-K hybrid recommendations.
        If candidate_track_ids is passed (e.g., songs stored offline on a user's phone),
        recommendations are restricted to that local library!
        """
        num_tracks = len(self.tracks_df)

        # Handle Cold-Start user (new user not yet in training matrix)
        if user_id not in self.user_id_to_idx:
            # Fallback to global interaction popularity
            popularity = np.asarray(self.user_item_matrix.sum(axis=0)).ravel()
            hybrid_scores = self._min_max_normalize(popularity)
            played_indices = set()
        else:
            u_idx = self.user_id_to_idx[user_id]
            user_row = self.user_item_matrix[u_idx]
            played_indices = set(user_row.indices)

            # A. Collaborative Filtering scores across all items
            cf_raw = self.als_model.user_factors[u_idx] @ self.als_model.item_factors.T
            cf_norm = self._min_max_normalize(cf_raw)

            # B. Content-Based scores weighted by user's implicit interaction strengths
            if len(played_indices) > 0:
                weights = user_row.data
                content_raw = (weights @ self.content_sim_matrix[user_row.indices]) / weights.sum()
            else:
                content_raw = np.zeros(num_tracks)
            content_norm = self._min_max_normalize(content_raw)

            # C. Hybrid Blend
            hybrid_scores = self.alpha * cf_norm + (1.0 - self.alpha) * content_norm

        # Apply filtering masks
        allowed_indices = set(range(num_tracks))
        if candidate_track_ids is not None:
            allowed_indices = {
                self.track_id_to_idx[tid]
                for tid in candidate_track_ids
                if tid in self.track_id_to_idx
            }
        if exclude_played:
            allowed_indices -= played_indices

        ranked_indices = sorted(
            allowed_indices, key=lambda idx: hybrid_scores[idx], reverse=True
        )[:top_k]

        results = []
        for idx in ranked_indices:
            row = self.tracks_df.iloc[idx]
            results.append(
                {
                    "track_id": row["track_id"],
                    "title": row["title"],
                    "artist": row["artist"],
                    "genre": row["genre"],
                    "hybrid_score": round(float(hybrid_scores[idx]), 4),
                }
            )
        return results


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
            # u1 loves dark Weeknd tracks and skipped Imagine Dragons
            {"user_id": "u1", "track_id": "t1", "play_count": 12, "avg_completion": 0.95, "repeat_count": 4, "skip_count": 0, "is_favorite": True},
            {"user_id": "u1", "track_id": "t6", "play_count": 2, "avg_completion": 0.15, "repeat_count": 0, "skip_count": 2, "is_favorite": False},
            # u2 shares taste with u1 (likes t1 and t3)
            {"user_id": "u2", "track_id": "t1", "play_count": 8, "avg_completion": 0.90, "repeat_count": 2, "skip_count": 0, "is_favorite": True},
            {"user_id": "u2", "track_id": "t3", "play_count": 10, "avg_completion": 0.92, "repeat_count": 3, "skip_count": 0, "is_favorite": True},
            # u3 loves upbeat pop
            {"user_id": "u3", "track_id": "t4", "play_count": 15, "avg_completion": 0.98, "repeat_count": 5, "skip_count": 0, "is_favorite": True},
            {"user_id": "u3", "track_id": "t5", "play_count": 9, "avg_completion": 0.88, "repeat_count": 1, "skip_count": 0, "is_favorite": False},
        ]
    )

    model = HybridMusicRecommender(factors=8, iterations=20, alpha=0.6)
    model.fit(tracks, interactions)

    print("Top recommendations for u1:")
    for rec in model.recommend("u1", top_k=3):
        print(rec)