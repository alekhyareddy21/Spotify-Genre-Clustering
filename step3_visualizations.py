import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# ============================================================
# STEP 3: DATA ANALYSIS & VISUALIZATIONS
# ============================================================

df = pd.read_csv('data/spotify_cleaned.csv')

features = [
    'danceability', 'energy', 'loudness',
    'speechiness', 'acousticness', 'instrumentalness',
    'liveness', 'valence', 'tempo'
]

colors = ['#1DB954', '#191414', '#2D46B9', '#E8115B', '#FF7C00', '#148A08']

print("=" * 60)
print("STEP 3: DATA ANALYSIS & VISUALIZATIONS")
print("=" * 60)

# --- PLOT 1: Feature Distributions ---
fig, axes = plt.subplots(3, 3, figsize=(16, 12))
fig.suptitle('Spotify - Feature Distributions', fontsize=18, fontweight='bold', color='#1DB954')
fig.patch.set_facecolor('#0D0D0D')

for idx, feat in enumerate(features):
    ax = axes[idx // 3][idx % 3]
    ax.set_facecolor('#1a1a1a')
    ax.hist(df[feat], bins=40, color=colors[idx % len(colors)], alpha=0.85, edgecolor='black')
    ax.set_title(feat.capitalize(), color='white', fontsize=12, fontweight='bold')
    ax.tick_params(colors='gray')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['bottom'].set_color('#333')
    ax.spines['left'].set_color('#333')

plt.tight_layout()
plt.savefig('outputs/01_feature_distributions.png', dpi=150, bbox_inches='tight', facecolor='#0D0D0D')
plt.close()
print("Saved: outputs/01_feature_distributions.png")

# --- PLOT 2: Genre Distribution ---
fig, axes = plt.subplots(1, 2, figsize=(16, 6))
fig.patch.set_facecolor('#0D0D0D')
fig.suptitle('Genre Analysis', fontsize=18, fontweight='bold', color='#1DB954')

genre_counts = df['playlist_genre'].value_counts()

ax = axes[0]
ax.set_facecolor('#1a1a1a')
bars = ax.bar(genre_counts.index, genre_counts.values, color=colors, edgecolor='black')
ax.set_title('Songs per Genre', color='white', fontsize=13, fontweight='bold')
ax.tick_params(colors='gray')
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.spines['bottom'].set_color('#333')
ax.spines['left'].set_color('#333')
for bar in bars:
    ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 50,
            f'{int(bar.get_height())}', ha='center', color='white', fontsize=9)

ax = axes[1]
ax.set_facecolor('#1a1a1a')
wedges, texts, autotexts = ax.pie(
    genre_counts.values, labels=genre_counts.index,
    autopct='%1.1f%%', colors=colors, startangle=90
)
for text in texts:
    text.set_color('white')
for at in autotexts:
    at.set_color('white')
ax.set_title('Genre % Distribution', color='white', fontsize=13, fontweight='bold')

plt.tight_layout()
plt.savefig('outputs/02_genre_distribution.png', dpi=150, bbox_inches='tight', facecolor='#0D0D0D')
plt.close()
print("Saved: outputs/02_genre_distribution.png")

# --- PLOT 3: Feature by Genre (Box Plots) ---
fig, axes = plt.subplots(3, 3, figsize=(18, 13))
fig.suptitle('Feature Distribution by Genre', fontsize=18, fontweight='bold', color='#1DB954')
fig.patch.set_facecolor('#0D0D0D')

for idx, feat in enumerate(features):
    ax = axes[idx // 3][idx % 3]
    ax.set_facecolor('#1a1a1a')
    data_by_genre = [df[df['playlist_genre'] == g][feat].values for g in genre_counts.index]
    bp = ax.boxplot(data_by_genre, patch_artist=True,
                    medianprops=dict(color='white', linewidth=2))
    for patch, color in zip(bp['boxes'], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)
    ax.set_xticks(range(1, len(genre_counts) + 1))
    ax.set_xticklabels(genre_counts.index, rotation=30, color='gray', fontsize=8)
    ax.set_title(feat.capitalize(), color='white', fontsize=11, fontweight='bold')
    ax.tick_params(colors='gray')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['bottom'].set_color('#333')
    ax.spines['left'].set_color('#333')

plt.tight_layout()
plt.savefig('outputs/03_feature_by_genre.png', dpi=150, bbox_inches='tight', facecolor='#0D0D0D')
plt.close()
print("Saved: outputs/03_feature_by_genre.png")

# --- PLOT 4: Popularity Analysis ---
fig, axes = plt.subplots(1, 2, figsize=(16, 6))
fig.patch.set_facecolor('#0D0D0D')
fig.suptitle('Popularity Analysis', fontsize=18, fontweight='bold', color='#1DB954')

ax = axes[0]
ax.set_facecolor('#1a1a1a')
pop_by_genre = df.groupby('playlist_genre')['track_popularity'].mean().sort_values(ascending=False)
bars = ax.barh(pop_by_genre.index, pop_by_genre.values, color=colors[:len(pop_by_genre)])
ax.set_title('Average Popularity by Genre', color='white', fontsize=13, fontweight='bold')
ax.tick_params(colors='gray')
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.spines['bottom'].set_color('#333')
ax.spines['left'].set_color('#333')
for bar in bars:
    ax.text(bar.get_width() + 0.5, bar.get_y() + bar.get_height() / 2,
            f'{bar.get_width():.1f}', va='center', color='white', fontsize=9)

ax = axes[1]
ax.set_facecolor('#1a1a1a')
ax.scatter(df['energy'], df['track_popularity'], alpha=0.1, color='#1DB954', s=3)
ax.set_xlabel('Energy', color='gray')
ax.set_ylabel('Popularity', color='gray')
ax.set_title('Energy vs Popularity', color='white', fontsize=13, fontweight='bold')
ax.tick_params(colors='gray')
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.spines['bottom'].set_color('#333')
ax.spines['left'].set_color('#333')

plt.tight_layout()
plt.savefig('outputs/04_popularity_analysis.png', dpi=150, bbox_inches='tight', facecolor='#0D0D0D')
plt.close()
print("Saved: outputs/04_popularity_analysis.png")

print("\nAll visualizations complete!")
