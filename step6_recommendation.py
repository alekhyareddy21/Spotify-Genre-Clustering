import pandas as pd

# ============================================================
# STEP 6: RECOMMENDATION SYSTEM
# ============================================================

df = pd.read_csv('data/spotify_clustered.csv')

features = [
    'danceability', 'energy', 'loudness',
    'speechiness', 'acousticness', 'instrumentalness',
    'liveness', 'valence', 'tempo'
]

print("=" * 60)
print("STEP 6: RECOMMENDATION SYSTEM")
print("=" * 60)

def recommend_songs(song_name, df, n=5):
    """
    Given a song name, find its cluster and recommend
    similar songs from the same cluster.
    """
    # Search for song
    matches = df[df['track_name'].str.lower().str.contains(song_name.lower())]

    if matches.empty:
        print(f"Song '{song_name}' not found in dataset!")
        return

    song = matches.iloc[0]
    cluster_id = song['cluster']

    print(f"\nInput Song  : {song['track_name']}")
    print(f"Artist      : {song['track_artist']}")
    print(f"Genre       : {song['playlist_genre']}")
    print(f"Cluster     : {cluster_id}")
    print(f"Popularity  : {song['track_popularity']}")

    # Get songs from same cluster
    cluster_songs = df[df['cluster'] == cluster_id]
    cluster_songs = cluster_songs[cluster_songs['track_name'] != song['track_name']]

    # Sample recommendations
    recs = cluster_songs.sample(min(n, len(cluster_songs)), random_state=42)[
        ['track_name', 'track_artist', 'playlist_genre', 'track_popularity']
    ]

    print(f"\n--- Top {n} Recommended Songs ---")
    print(recs.to_string(index=False))
    print()


# Test with different songs
recommend_songs("Believer", df, n=5)
recommend_songs("Memories", df, n=5)
recommend_songs("Rockstar", df, n=5)


# --- Final Summary ---
print("=" * 60)
print("PROJECT SUMMARY")
print("=" * 60)
print(f"""
Dataset       : {df.shape[0]:,} songs
Features Used : 9 audio features
Algorithm     : K-Means Clustering
Clusters      : 6

Cluster Distribution:
{df['cluster'].value_counts().sort_index().to_string()}

Genre Distribution:
{df['playlist_genre'].value_counts().to_string()}

Files created:
  data/spotify_dataset.csv      - Original data
  data/spotify_cleaned.csv      - Cleaned data
  data/spotify_clustered.csv    - Data with cluster labels
  outputs/01_feature_distributions.png
  outputs/02_genre_distribution.png
  outputs/03_feature_by_genre.png
  outputs/04_popularity_analysis.png
  outputs/05_correlation_matrix.png
  outputs/06_optimal_clusters.png
  outputs/07_pca_clusters.png
  outputs/08_cluster_profiles.png
""")
