from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Iterable, Optional, Sequence

import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import StandardScaler


DEFAULT_FEATURES = [
    "danceability",
    "energy",
    "speechiness",
    "acousticness",
    "instrumentalness",
    "liveness",
    "valence",
    "tempo",
    "popularity",
]

SKIP_FEATURES = {"key", "mode", "time_signature"}

LOW_QUALITY_TITLE_MARKERS = (
    "remix",
    "radio edit",
    "live",
    "acoustic",
    "cover",
    "instrumental",
    "edit",
    "version",
    "karaoke",
    "re-record",
    "sped up",
    "slowed",
    "nightcore",
)


@dataclass
class RecommendationResult:
    track_name: str
    artists: str
    track_genre: Optional[str] = None
    popularity: Optional[float] = None


class MusicRecommender:
    def __init__(self, df: pd.DataFrame, features: Optional[Iterable[str]] = None):
        self.df = df.copy()
        self.raw_features = [f for f in (list(features) if features is not None else DEFAULT_FEATURES) if f in self.df.columns]
        self.features = [feature for feature in self.raw_features if feature not in SKIP_FEATURES]
        if not self.features:
            raise ValueError("No supported feature columns found in dataframe")

        self.engineered_frame = self._engineer_features(self.df)
        self.weights = self._compute_feature_weights(self.engineered_frame[self.features])
        weighted_features = self._build_weighted_feature_frame(self.engineered_frame)
        self.scaler = StandardScaler()
        self.feature_matrix = self.scaler.fit_transform(weighted_features)
        self._normalized_titles = self.df["track_name"].astype(str).map(self._normalize_text) if "track_name" in self.df.columns else pd.Series(dtype=str)
        self._normalized_artists = self.df["artists"].astype(str).map(self._normalize_text) if "artists" in self.df.columns else pd.Series(dtype=str)
        self._feature_ranges = {
            feature: (
                float(self.engineered_frame[feature].quantile(0.05)),
                float(self.engineered_frame[feature].quantile(0.95)),
            )
            for feature in self.features
        }

    def _engineer_features(self, frame: pd.DataFrame) -> pd.DataFrame:
        engineered = frame.copy()

        if "popularity" in engineered.columns:
            popularity = pd.to_numeric(engineered["popularity"], errors="coerce").fillna(0).clip(lower=0)
            engineered["popularity"] = np.log1p(popularity)

        if "tempo" in engineered.columns:
            tempo = pd.to_numeric(engineered["tempo"], errors="coerce").fillna(engineered["tempo"].median())
            lower, upper = tempo.quantile(0.02), tempo.quantile(0.98)
            engineered["tempo"] = tempo.clip(lower=lower, upper=upper)

        for column in self.features:
            engineered[column] = pd.to_numeric(engineered[column], errors="coerce").fillna(0)

        if {"energy", "danceability"}.issubset(engineered.columns):
            engineered["dance_energy"] = engineered["danceability"] * engineered["energy"]
        if {"energy", "valence"}.issubset(engineered.columns):
            engineered["mood_uplift"] = engineered["energy"] * engineered["valence"]
        if {"acousticness", "energy"}.issubset(engineered.columns):
            engineered["chill_score"] = engineered["acousticness"] * (1 - engineered["energy"])
        if {"instrumentalness", "speechiness"}.issubset(engineered.columns):
            engineered["texture_score"] = engineered["instrumentalness"] * (1 - engineered["speechiness"])
        if {"liveness", "energy"}.issubset(engineered.columns):
            engineered["live_intensity"] = engineered["liveness"] * engineered["energy"]

        return engineered

    def _compute_feature_weights(self, feature_frame: pd.DataFrame) -> dict[str, float]:
        variances = feature_frame.var(axis=0).replace([np.inf, -np.inf], np.nan).fillna(0)
        if variances.sum() <= 0:
            return {feature: 1.0 for feature in feature_frame.columns}

        normalized = variances / variances.sum()
        weights = {}
        for feature, value in normalized.items():
            # keep weights in a stable range so no single feature dominates completely
            weights[feature] = float(0.75 + (value * 3.5))

        # make important musical dimensions slightly more influential by default
        for feature in ("energy", "danceability", "valence"):
            if feature in weights:
                weights[feature] += 0.2
        if "tempo" in weights:
            weights["tempo"] *= 0.85
        if "popularity" in weights:
            weights["popularity"] *= 0.65

        return weights

    def _build_weighted_feature_frame(self, frame: pd.DataFrame) -> pd.DataFrame:
        features = frame[self.features].fillna(0).copy()
        for feature in self.features:
            features[feature] = features[feature] * self.weights.get(feature, 1.0)
        return features

    @staticmethod
    def _normalize_text(value: str) -> str:
        value = str(value).lower().strip()
        value = re.sub(r"\([^)]*\)", " ", value)
        value = re.sub(r"\[[^\]]*\]", " ", value)
        value = re.sub(r"[^a-z0-9]+", " ", value)
        return re.sub(r"\s+", " ", value).strip()

    def _has_low_quality_marker(self, title: str) -> bool:
        normalized = self._normalize_text(title)
        return any(marker in normalized for marker in LOW_QUALITY_TITLE_MARKERS)

    def _is_original_version(self, title: str) -> bool:
        normalized = self._normalize_text(title)
        if any(marker in normalized for marker in LOW_QUALITY_TITLE_MARKERS):
            return False
        if any(marker in normalized for marker in ("original", "album version")):
            return True
        return True

    def _exact_match_mask(self, song_name: str, artist_name: Optional[str] = None) -> pd.Series:
        if "track_name" not in self.df.columns:
            raise ValueError("Expected a 'track_name' column in the dataset")

        target_title = self._normalize_text(song_name)
        title_mask = self._normalized_titles == target_title
        if artist_name and "artists" in self.df.columns:
            target_artist = self._normalize_text(artist_name)
            artist_mask = self._normalized_artists.str.contains(re.escape(target_artist), na=False)
            return title_mask & artist_mask
        return title_mask

    def find_song_matches(self, song_name: str) -> pd.DataFrame:
        if "track_name" not in self.df.columns:
            raise ValueError("Expected a 'track_name' column in the dataset")

        exact_matches = self.df[self._exact_match_mask(song_name)]
        if len(exact_matches) > 0:
            return exact_matches

        partial_matches = self.df[self.df["track_name"].astype(str).str.contains(song_name, case=False, na=False)]
        if len(partial_matches) == 0:
            return partial_matches

        ranked = partial_matches.copy()
        ranked["_match_priority"] = 0
        if "track_name" in ranked.columns:
            ranked.loc[ranked["track_name"].astype(str).str.lower() == song_name.lower(), "_match_priority"] = 5
            ranked.loc[ranked["track_name"].astype(str).str.contains(song_name, case=False, na=False), "_match_priority"] += 1
            ranked.loc[ranked["track_name"].astype(str).str.contains(r"\b(original|album version)\b", case=False, na=False), "_match_priority"] += 3
            ranked.loc[ranked["track_name"].astype(str).str.contains(r"\b(remix|radio edit|live|acoustic|cover|instrumental|sped up|slowed|nightcore)\b", case=False, na=False), "_match_priority"] -= 3
            ranked.loc[ranked["track_name"].astype(str).map(self._is_original_version), "_match_priority"] += 1
        if "artists" in ranked.columns:
            artist_rank_boost = ranked["artists"].astype(str).str.contains("ed sheeran", case=False, na=False)
            ranked.loc[artist_rank_boost, "_match_priority"] += 2

        ranked = ranked.sort_values(["_match_priority", "popularity"], ascending=[False, False], kind="mergesort")
        return ranked.drop(columns=["_match_priority"])

    def _resolve_seed_indices(self, song_names: Sequence[str], artist_names: Optional[Sequence[Optional[str]]] = None) -> list[int]:
        selected_indices: list[int] = []
        for i, song_name in enumerate(song_names):
            artist_name = None if artist_names is None or i >= len(artist_names) else artist_names[i]
            matches = self.df[self._exact_match_mask(song_name, artist_name)]
            if len(matches) == 0:
                matches = self.find_song_matches(song_name)
            if len(matches) > 0:
                selected_indices.append(int(matches.index[0]))
        return selected_indices

    def _recommend_from_indices(
        self,
        selected_indices: Sequence[int],
        n: int = 10,
        preferred_genres: Optional[Sequence[str]] = None,
    ) -> Optional[pd.DataFrame]:
        if not selected_indices:
            return None

        seed_vector = self.feature_matrix[list(selected_indices)].mean(axis=0, keepdims=True)
        similarities = cosine_similarity(seed_vector, self.feature_matrix)[0]

        candidate_frame = self.df.copy()
        candidate_frame["_similarity"] = similarities
        candidate_frame["_music_affinity"] = 0.0

        if {"dance_energy", "mood_uplift", "chill_score", "texture_score", "live_intensity"}.intersection(self.engineered_frame.columns):
            affinity = pd.Series(0.0, index=candidate_frame.index)
            if "dance_energy" in self.engineered_frame.columns:
                affinity += self.engineered_frame["dance_energy"] * 0.15
            if "mood_uplift" in self.engineered_frame.columns:
                affinity += self.engineered_frame["mood_uplift"] * 0.1
            if "chill_score" in self.engineered_frame.columns:
                affinity += self.engineered_frame["chill_score"] * 0.08
            if "texture_score" in self.engineered_frame.columns:
                affinity += self.engineered_frame["texture_score"] * 0.05
            if "live_intensity" in self.engineered_frame.columns:
                affinity += self.engineered_frame["live_intensity"] * 0.05
            candidate_frame["_music_affinity"] = affinity
            candidate_frame["_similarity"] += candidate_frame["_music_affinity"]

        if preferred_genres and "track_genre" in candidate_frame.columns:
            preferred_genres = [genre for genre in preferred_genres if pd.notna(genre)]
            if preferred_genres:
                genre_mask = candidate_frame["track_genre"].astype(str).isin(preferred_genres)
                candidate_frame.loc[genre_mask, "_similarity"] += 0.12

        if "track_name" in candidate_frame.columns:
            candidate_frame = candidate_frame[~candidate_frame["track_name"].astype(str).map(self._has_low_quality_marker)]

        candidate_frame = candidate_frame.loc[~candidate_frame.index.isin(selected_indices)]
        candidate_frame = candidate_frame.sort_values(["_similarity", "popularity"], ascending=[False, False], kind="mergesort")

        columns = [c for c in ["track_name", "artists", "track_genre", "popularity"] if c in candidate_frame.columns]
        return candidate_frame[columns].head(n)

    def explain_track(self, track_index: int) -> dict[str, float | str]:
        if track_index not in self.df.index:
            raise IndexError("Track index is out of bounds for this dataset")

        raw_row = self.df.loc[track_index]
        engineered_row = self.engineered_frame.loc[track_index] if track_index in self.engineered_frame.index else None

        explanation = {
            "track_name": str(raw_row.get("track_name", "")),
            "artists": str(raw_row.get("artists", "")),
            "track_genre": str(raw_row.get("track_genre", "")),
        }

        if engineered_row is not None:
            for feature in ["danceability", "energy", "valence", "tempo", "popularity"]:
                if feature in engineered_row:
                    explanation[feature] = float(engineered_row[feature])
        return explanation

    def feature_summary(self) -> dict[str, dict[str, float]]:
        summary: dict[str, dict[str, float]] = {}
        for feature in self.features:
            feature_series = self.engineered_frame[feature]
            low, high = self._feature_ranges[feature]
            summary[feature] = {
                "mean": float(feature_series.mean()),
                "std": float(feature_series.std()),
                "min": float(feature_series.min()),
                "max": float(feature_series.max()),
                "q05": low,
                "q95": high,
                "weight": float(self.weights.get(feature, 1.0)),
            }
        return summary

    def recommend_from_song(self, song_name: str, n: int = 10, artist_name: Optional[str] = None) -> Optional[pd.DataFrame]:
        selected_indices = self._resolve_seed_indices([song_name], [artist_name])
        if not selected_indices:
            return None

        preferred_genres = []
        if "track_genre" in self.df.columns:
            preferred_genres = self.df.loc[selected_indices, "track_genre"].dropna().astype(str).tolist()

        return self._recommend_from_indices(selected_indices, n=n, preferred_genres=preferred_genres)

    def recommend_from_songs(
        self,
        song_names: Iterable[str],
        n: int = 10,
        artist_names: Optional[Iterable[Optional[str]]] = None,
    ) -> Optional[pd.DataFrame]:
        artist_list = list(artist_names) if artist_names is not None else None
        selected_indices = self._resolve_seed_indices(list(song_names), artist_list)
        if not selected_indices:
            return None

        preferred_genres = []
        if "track_genre" in self.df.columns:
            preferred_genres = self.df.loc[selected_indices, "track_genre"].dropna().astype(str).tolist()

        return self._recommend_from_indices(selected_indices, n=n, preferred_genres=preferred_genres)
