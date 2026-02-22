import pandas as pd

# ============================================================
# STEP 2: DATA PRE-PROCESSING
# ============================================================

df = pd.read_csv('data/spotify_dataset.csv')

print("=" * 60)
print("STEP 2: DATA PRE-PROCESSING")
print("=" * 60)

# Check Missing Values
print(f"\n--- Missing Values ---")
missing = df.isnull().sum()
print(missing[missing > 0])

# Check Duplicates
print(f"\n--- Duplicate Rows ---")
print(f"Total duplicates: {df.duplicated().sum()}")

# Remove missing values
df.dropna(inplace=True)
df.drop_duplicates(inplace=True)
df.reset_index(drop=True, inplace=True)

print(f"\n--- After Cleaning ---")
print(f"Shape: {df.shape}")

# Numerical features we will use
features = [
    'danceability', 'energy', 'loudness',
    'speechiness', 'acousticness', 'instrumentalness',
    'liveness', 'valence', 'tempo'
]

print(f"\n--- Statistics of Audio Features ---")
print(df[features].describe().round(3))

# Save cleaned data
df.to_csv('data/spotify_cleaned.csv', index=False)
print(f"\nCleaned data saved to: data/spotify_cleaned.csv")
