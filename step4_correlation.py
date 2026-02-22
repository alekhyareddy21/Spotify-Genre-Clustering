import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# ============================================================
# STEP 4: CORRELATION MATRIX
# ============================================================

df = pd.read_csv('data/spotify_cleaned.csv')

features = [
    'danceability', 'energy', 'loudness',
    'speechiness', 'acousticness', 'instrumentalness',
    'liveness', 'valence', 'tempo', 'track_popularity'
]

print("=" * 60)
print("STEP 4: CORRELATION MATRIX")
print("=" * 60)

corr_matrix = df[features].corr()

print(f"\nCorrelation Matrix:\n")
print(corr_matrix.round(3))

print(f"\nTop correlations with Popularity:")
pop_corr = corr_matrix['track_popularity'].drop('track_popularity').sort_values(key=abs, ascending=False)
print(pop_corr.round(3))

# Plot
fig, ax = plt.subplots(figsize=(12, 10))
fig.patch.set_facecolor('#0D0D0D')
ax.set_facecolor('#1a1a1a')

mask = np.zeros_like(corr_matrix, dtype=bool)
mask[np.triu_indices_from(mask)] = True

cmap = sns.diverging_palette(10, 133, as_cmap=True)

sns.heatmap(
    corr_matrix, mask=mask, annot=True, fmt='.2f', cmap=cmap,
    center=0, square=True, linewidths=0.5, linecolor='#333',
    annot_kws={'size': 10, 'color': 'white'},
    cbar_kws={'shrink': 0.8}, ax=ax
)

ax.set_title('Correlation Matrix of Audio Features', fontsize=16,
             fontweight='bold', color='#1DB954', pad=20)
ax.tick_params(colors='white', labelsize=10)

plt.tight_layout()
plt.savefig('outputs/05_correlation_matrix.png', dpi=150, bbox_inches='tight', facecolor='#0D0D0D')
plt.close()
print("\nSaved: outputs/05_correlation_matrix.png")
