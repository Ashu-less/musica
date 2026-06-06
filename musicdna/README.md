# MusicDNA

MusicDNA is a Spotify-style recommendation prototype built with Python and Streamlit.

## Structure

- `data/spotify_tracks.csv` - your dataset
- `models/recommender.py` - content-based recommendation engine
- `app.py` - Streamlit frontend
- `test.py` - terminal lookup and recommendation check

## Run locally

```bash
pip install -r requirements.txt
python test.py
streamlit run app.py
```

## What it does

- Finds songs by partial title match
- Builds a taste vector from one or more favorite tracks
- Recommends similar songs with cosine similarity
- Shows a simple music personality summary from audio features

## Expected columns

The dataset should include some of these columns:

- `track_name`
- `artists`
- `track_genre`
- `danceability`
- `energy`
- `speechiness`
- `acousticness`
- `instrumentalness`
- `liveness`
- `valence`
- `tempo`
- `popularity`

## Notes

If your CSV is not named `spotify_tracks.csv`, place it in `data/` and update the path in `test.py` or upload it in the Streamlit sidebar.
