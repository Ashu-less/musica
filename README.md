# MusicDNA

MusicDNA is a Streamlit front-end + Python backend prototype for building Spotify-style recommendations and a simple "music personality" summary from a Spotify tracks CSV.

Project layout

musicdna/
- data/ (your dataset can live here or use the Downloads path)
- app.py
- requirements.txt

Quick start

1. Place your `spotify_tracks.csv` in `~/Downloads/spotify_tracks.csv` (the app will detect it), or use the file uploader in the sidebar.
2. Create a virtual environment and install requirements:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r musicdna/requirements.txt
```

3. Run the app:

```bash
streamlit run musicdna/app.py
```

Notes
- The app expects common Spotify audio feature columns like `danceability`, `energy`, `valence`, etc. If your CSV has different column names, adjust `get_feature_cols` in `app.py`.
- This is a starter prototype: the recommender uses a simple k-NN on standardized audio features. You can extend it with collaborative filtering, more metadata, or embeddings.

Deployment

You can deploy to Streamlit Community Cloud by linking your repo and setting the app path to `musicdna/app.py`.
