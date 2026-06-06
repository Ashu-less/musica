from pathlib import Path

import pandas as pd

from models.recommender import MusicRecommender


DATA_PATH = Path(__file__).parent / "data" / "spotify_tracks.csv"


def main() -> None:
	df = pd.read_csv(DATA_PATH)

	print(df.head())
	print()
	print("Shape:", df.shape)
	print()
	print(df.columns.tolist())
	print()

	recommender = MusicRecommender(df)
	feature_summary = recommender.feature_summary()
	print("Feature summary:")
	for name, stats in feature_summary.items():
		print(name, stats)
	print()

	song = "Shape of You"
	artist = "Ed Sheeran"
	matches = recommender.find_song_matches(song)
	print(f"Matches for {song!r}:")
	if len(matches) == 0:
		print("No matches found")
	else:
		print(matches[[c for c in ["track_name", "artists"] if c in matches.columns]].head())

	print()
	exact_recs = recommender.recommend_from_song(song, artist_name=artist, n=10)
	print(f"Recommendations for {song!r} by {artist!r}:")
	if exact_recs is None:
		print("No recommendations found")
	else:
		print(exact_recs)
		first_index = exact_recs.index[0]
		print("Explanation for top recommendation:")
		print(recommender.explain_track(first_index))

	print()
	combo_recs = recommender.recommend_from_songs(["FE!N", "Goosebumps", "SICKO MODE"], n=10)
	print("Recommendations for multi-song taste profile:")
	if combo_recs is None:
		print("No recommendations found")
	else:
		print(combo_recs)


if __name__ == "__main__":
	main()