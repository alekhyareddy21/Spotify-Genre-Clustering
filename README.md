# Spotify Genre Segmentation - Major Project

## Folder Structure
```
Spotify_Genre_Project/
│
├── data/
│   ├── spotify_dataset.csv      ← Original dataset (put here)
│   ├── spotify_cleaned.csv      ← Auto-generated after step 2
│   └── spotify_clustered.csv   ← Auto-generated after step 5
│
├── outputs/                     ← All graphs saved here
│   ├── 01_feature_distributions.png
│   ├── 02_genre_distribution.png
│   ├── 03_feature_by_genre.png
│   ├── 04_popularity_analysis.png
│   ├── 05_correlation_matrix.png
│   ├── 06_optimal_clusters.png
│   ├── 07_pca_clusters.png
│   └── 08_cluster_profiles.png
│
├── step1_load_data.py           ← Load & explore data
├── step2_preprocessing.py       ← Clean data
├── step3_visualizations.py      ← Draw all graphs
├── step4_correlation.py         ← Correlation matrix
├── step5_clustering.py          ← K-Means model
├── step6_recommendation.py      ← Recommendation system
│
└── run_all.py                   ← Run everything at once
```

## How to Run

### Option 1: Run all steps at once
```bash
python run_all.py
```

### Option 2: Run step by step
```bash
python step1_load_data.py
python step2_preprocessing.py
python step3_visualizations.py
python step4_correlation.py
python step5_clustering.py
python step6_recommendation.py
```

## Requirements
```bash
pip install pandas numpy matplotlib seaborn scikit-learn
```
