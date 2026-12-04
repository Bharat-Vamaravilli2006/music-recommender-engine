import re
from rapidfuzz import process, fuzz


class TrackEntityResolver:
    def __init__(self, canonical_tracks: list[dict]):
        """
        canonical_tracks: list of dicts, e.g.
        [{"track_id": "t1", "title": "Starboy", "artist": "The Weeknd"}, ...]
        """
        self.tracks = canonical_tracks
        self.lookup = {
            f"{t['title'].lower()} - {t['artist'].lower()}": t
            for t in canonical_tracks
        }
        self.choices = list(self.lookup.keys())

    @staticmethod
    def clean_filename(raw_filename: str) -> str:
        # 1. Remove file extension
        name = re.sub(r"\.(mp3|m4a|flac|wav|ogg)$", "", raw_filename, flags=re.IGNORECASE)
        # 2. Remove leading track numbers (e.g., "01 - ", "04. ")
        name = re.sub(r"^\d+[\s._-]+", "", name)
        # 3. Remove bracketed/parenthetical tags like [320kbps], (Official Video), (Lyrics)
        name = re.sub(r"[\[(].*?[\])]", "", name)
        # 4. Replace underscores with spaces and collapse extra whitespace
        name = name.replace("_", " ")
        name = re.sub(r"\s+", " ", name).strip().lower()
        return name

    def resolve(self, raw_filename: str, threshold: int = 75) -> dict | None:
        cleaned = self.clean_filename(raw_filename)
        match = process.extractOne(
            cleaned,
            self.choices,
            scorer=fuzz.WRatio,
            score_cutoff=threshold,
        )
        if not match:
            return None

        matched_key, score, _ = match
        return {
            "raw_input": raw_filename,
            "cleaned_query": cleaned,
            "matched_track": self.lookup[matched_key],
            "confidence": round(score, 2),
        }


if __name__ == "__main__":
    catalog = [
        {"track_id": "101", "title": "Starboy", "artist": "The Weeknd"},
        {"track_id": "102", "title": "Blinding Lights", "artist": "The Weeknd"},
        {"track_id": "103", "title": "Shape of You", "artist": "Ed Sheeran"},
    ]
    resolver = TrackEntityResolver(catalog)
    test_files = [
        "04_The_Weeknd_-_Starboy_(Official_Video)_[320kbps].mp3",
        "blinding lights weeknd.m4a",
        "01. Ed Sheeran - Shape of You [Lyrics].flac",
    ]
    for f in test_files:
        print(resolver.resolve(f))