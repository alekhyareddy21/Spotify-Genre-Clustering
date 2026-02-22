import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score

# ============================================================
# STEP 5: K-MEANS CLUSTERING
# ============================================================

df = pd.read_csv('data/spotify_cleaned.csv')

features = [
    'danceability', 'energy', 'loudness',
    'speechiness', 'acousticness', 'instrumentalness',
    'liveness', 'valence', 'tempo'
]

colors = ['#1DB954', '#E8115B', '#2D46B9', '#FF7C00', '#148A08', '#9B59B6']

print("=" * 60)
print("STEP 5: K-MEANS CLUSTERING")
print("=" * 60)

# --- Scale features ---
scaler = StandardScaler()
X_scaled = scaler.fit_transform(df[features])
print("Features scaled using StandardScaler")

# --- Elbow Method + Silhouette Score ---
print("\nFinding optimal K (this may take a minute)...")
inertia = []
silhouette = []
K_range = range(2, 11)

for k in K_range:
    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels = km.fit_predict(X_scaled)
    inertia.append(km.inertia_)
    silhouette.append(silhouette_score(X_scaled, labels, sample_size=3000))
    print(f"  K={k} | Inertia={km.inertia_:.0f} | Silhouette={silhouette[-1]:.4f}")

# Plot
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.patch.set_facecolor('#0D0D0D')
fig.suptitle('Finding Optimal K', fontsize=16, fontweight='bold', color='#1DB954')

ax = axes[0]
ax.set_facecolor('#1a1a1a')
ax.plot(list(K_range), inertia, 'o-', color='#1DB954', linewidth=2, markersize=8)
ax.axvline(x=6, color='#E8115B', linestyle='--', alpha=0.8, label='K=6 (Elbow)')
ax.set_xlabel('Number of Clusters (K)', color='gray')
ax.set_ylabel('Inertia', color='gray')
ax.set_title('Elbow Method', color='white', fontsize=13, fontweight='bold')
ax.tick_params(colors='gray')
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.spines['bottom'].set_color('#333')
ax.spines['left'].set_color('#333')
ax.legend(facecolor='#1a1a1a', labelcolor='white')

ax = axes[1]
ax.set_facecolor('#1a1a1a')
ax.plot(list(K_range), silhouette, 's-', color='#2D46B9', linewidth=2, markersize=8)
ax.set_xlabel('Number of Clusters (K)', color='gray')
ax.set_ylabel('Silhouette Score', color='gray')
ax.set_title('Silhouette Score', color='white', fontsize=13, fontweight='bold')
ax.tick_params(colors='gray')
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.spines['bottom'].set_color('#333')
ax.spines['left'].set_color('#333')

plt.tight_layout()
plt.savefig('outputs/06_optimal_clusters.png', dpi=150, bbox_inches='tight', facecolor='#0D0D0D')
plt.close()
print("\nSaved: outputs/06_optimal_clusters.png")

# --- Final KMeans Model with K=6 ---
K_FINAL = 6
print(f"\nTraining Final KMeans with K={K_FINAL}...")
kmeans = KMeans(n_clusters=K_FINAL, random_state=42, n_init=10)
df['cluster'] = kmeans.fit_predict(X_scaled)

sil_score = silhouette_score(X_scaled, df['cluster'], sample_size=5000)
print(f"Final Silhouette Score: {sil_score:.4f}")

print(f"\nCluster Sizes:")
print(df['cluster'].value_counts().sort_index())

print(f"\nCluster vs Genre mapping:")
print(pd.crosstab(df['cluster'], df['playlist_genre']))

# --- PCA Visualization ---
pca = PCA(n_components=2, random_state=42)
X_pca = pca.fit_transform(X_scaled)
df['pca1'] = X_pca[:, 0]
df['pca2'] = X_pca[:, 1]
explained = pca.explained_variance_ratio_.sum() * 100
print(f"\nPCA Explained Variance: {explained:.1f}%")

fig, axes = plt.subplots(1, 2, figsize=(18, 7))
fig.patch.set_facecolor('#0D0D0D')
fig.suptitle('Cluster Visualization (PCA)', fontsize=18, fontweight='bold', color='#1DB954')

sample = df.sample(5000, random_state=42)

ax = axes[0]
ax.set_facecolor('#1a1a1a')
sc = ax.scatter(sample['pca1'], sample['pca2'], c=sample['cluster'],
                cmap='tab10', alpha=0.5, s=8)
legend1 = ax.legend(*sc.legend_elements(), title="Cluster",
                    facecolor='#1a1a1a', labelcolor='white')
legend1.get_title().set_color('white')
ax.add_artist(legend1)
ax.set_xlabel(f'PCA 1 ({pca.explained_variance_ratio_[0]*100:.1f}%)', color='gray')
ax.set_ylabel(f'PCA 2 ({pca.explained_variance_ratio_[1]*100:.1f}%)', color='gray')
ax.set_title('K-Means Clusters', color='white', fontsize=14, fontweight='bold')
ax.tick_params(colors='gray')
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.spines['bottom'].set_color('#333')
ax.spines['left'].set_color('#333')

ax = axes[1]
ax.set_facecolor('#1a1a1a')
genres = df['playlist_genre'].unique()
genre_color_map = dict(zip(genres, colors))
for genre in genres:
    mask = sample['playlist_genre'] == genre
    ax.scatter(sample.loc[mask, 'pca1'], sample.loc[mask, 'pca2'],
               c=genre_color_map[genre], alpha=0.5, s=8, label=genre)
ax.legend(facecolor='#1a1a1a', labelcolor='white', fontsize=9)
ax.set_xlabel(f'PCA 1 ({pca.explained_variance_ratio_[0]*100:.1f}%)', color='gray')
ax.set_ylabel(f'PCA 2 ({pca.explained_variance_ratio_[1]*100:.1f}%)', color='gray')
ax.set_title('Actual Genres', color='white', fontsize=14, fontweight='bold')
ax.tick_params(colors='gray')
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.spines['bottom'].set_color('#333')
ax.spines['left'].set_color('#333')

plt.tight_layout()
plt.savefig('outputs/07_pca_clusters.png', dpi=150, bbox_inches='tight', facecolor='#0D0D0D')
plt.close()
print("Saved: outputs/07_pca_clusters.png")

# --- Cluster Profiles ---
cluster_profiles = df.groupby('cluster')[features].mean()
norm_profiles = (cluster_profiles - cluster_profiles.min()) / (cluster_profiles.max() - cluster_profiles.min())

fig, ax = plt.subplots(figsize=(14, 7))
fig.patch.set_facecolor('#0D0D0D')
ax.set_facecolor('#1a1a1a')

x = np.arange(len(features))
width = 0.12

for i, cluster in enumerate(cluster_profiles.index):
    ax.bar(x + i * width, norm_profiles.loc[cluster], width=width,
           label=f'Cluster {cluster}', color=colors[i % len(colors)], alpha=0.85)

ax.set_xticks(x + width * 2.5)
ax.set_xticklabels([f.capitalize() for f in features], rotation=30, color='gray', fontsize=10)
ax.set_ylabel('Normalized Value', color='gray')
ax.set_title('Cluster Feature Profiles', fontsize=16, fontweight='bold', color='#1DB954')
ax.legend(facecolor='#1a1a1a', labelcolor='white')
ax.tick_params(colors='gray')
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.spines['bottom'].set_color('#333')
ax.spines['left'].set_color('#333')

plt.tight_layout()
plt.savefig('outputs/08_cluster_profiles.png', dpi=150, bbox_inches='tight', facecolor='#0D0D0D')
plt.close()
print("Saved: outputs/08_cluster_profiles.png")

# Save clustered dataset
df.to_csv('data/spotify_clustered.csv', index=False)
print("Saved: data/spotify_clustered.csv")

print("\nClustering Complete!")
