import os
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px

from models.recommender import MusicRecommender


DATA_DEFAULT = str(Path.home() / "Downloads" / "spotify_tracks.csv")


@st.cache_data
def load_data(path: str):
    df = pd.read_csv(path)
    return df


def get_feature_cols(df: pd.DataFrame):
    # common audio features in Spotify datasets
    candidates = [
        'danceability', 'energy', 'key', 'loudness', 'mode', 'speechiness',
        'acousticness', 'instrumentalness', 'liveness', 'valence', 'tempo'
    ]
    return [c for c in candidates if c in df.columns]


def personality_report(avg_features: pd.Series):
    # Simple heuristic personality mapping
    traits = {}
    if 'energy' in avg_features:
        traits['Energy'] = 'High' if avg_features['energy'] > 0.6 else 'Low'
    if 'valence' in avg_features:
        traits['Mood'] = 'Happy' if avg_features['valence'] > 0.6 else 'Moody'
    if 'acousticness' in avg_features:
        traits['Acoustic Preference'] = 'Acoustic' if avg_features['acousticness'] > 0.5 else 'Electronic/Produced'
    if 'danceability' in avg_features:
        traits['Groove'] = 'Danceable' if avg_features['danceability'] > 0.6 else 'Chill'
    return traits


def main():
    st.set_page_config(page_title="MusicDNA", layout="wide")
    st.title("MusicDNA — Spotify-style recommender & personality")

    st.sidebar.header("Dataset")
    uploaded = st.sidebar.file_uploader("Upload a Spotify CSV", type=['csv'])
    use_default = False
    if uploaded is None and os.path.exists(DATA_DEFAULT):
        use_default = st.sidebar.checkbox("Load dataset from Downloads/spotify_tracks.csv", value=True)

    if uploaded is not None:
        df = load_data(uploaded)
    elif use_default:
        df = load_data(DATA_DEFAULT)
    else:
        st.info("Upload your spotify_tracks.csv or place it in Downloads/spotify_tracks.csv")
        st.stop()

    st.sidebar.success(f"Loaded {len(df):,} tracks")

    st.header("Dataset sample")
    st.dataframe(df.head(10))

    feature_cols = get_feature_cols(df)
    if not feature_cols:
        st.error("No audio feature columns found in dataset. Expected columns like 'danceability', 'energy', 'valence'.")
        st.stop()

    recommender = MusicRecommender(df, features=feature_cols)

    st.sidebar.header("Find recommendations")
    title_col = None
    for col in ['name', 'track_name', 'title']:
        if col in df.columns:
            title_col = col
            break

    if title_col is None:
        st.error('No track title column found (expected name/track_name/title).')
        st.stop()

    # selection UI
    st.subheader("Choose your favorite tracks")
    sample_titles = df[title_col].dropna().astype(str).unique().tolist()
    selected_titles = st.multiselect("Select up to 5 tracks", options=sample_titles, max_selections=5)

    if not selected_titles:
        st.info("Select one or more favorite tracks to get recommendations.")
        st.stop()

    # map to indices (choose first match for each title)
    selected_indices = []
    for t in selected_titles:
        idx = df[df[title_col].astype(str) == t].index[0]
        selected_indices.append(int(idx))

    recs = recommender.recommend_from_songs(selected_titles, n=10)
    if recs is None or len(recs) == 0:
        st.warning("No recommendations found for the selected tracks.")
        st.stop()

    st.subheader("Recommendations")
    cols = st.columns(2)
    with cols[0]:
        st.write(recs[[title_col] + [c for c in ['artist', 'artists'] if c in recs.columns]])
    with cols[1]:
        st.write("Top audio features")
        avg_features = df.loc[selected_indices, feature_cols].mean()
        fig = px.bar(avg_features.sort_values(ascending=False), orientation='h', title='Average selected track features')
        st.plotly_chart(fig, use_container_width=True)

    st.subheader("Music Personality Report")
    traits = personality_report(avg_features)
    for k, v in traits.items():
        st.metric(k, v)

    st.subheader("Feature radar of recommendations")
    # radar needs long format
    if len(feature_cols) >= 3:
        radar_df = recs.merge(df[feature_cols], left_index=True, right_index=True, how='left').fillna(0)
        avg = radar_df[feature_cols].mean().to_frame().T
        avg['label'] = 'average'
        radar_df = radar_df[feature_cols].copy()
        radar_df['label'] = [f"rec_{i}" for i in range(len(radar_df))]
        plot_df = pd.concat([avg, radar_df], ignore_index=True)
        fig2 = px.line_polar(plot_df, r=feature_cols, theta=feature_cols, line_close=True, color='label')
        st.plotly_chart(fig2, use_container_width=True)


if __name__ == '__main__':
    main()
