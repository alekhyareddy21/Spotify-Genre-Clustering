import pandas as pd

# ============================================================
# STEP 1: DATA LOADING
# ============================================================

df = pd.read_csv('data/spotify_dataset.csv')

print("=" * 60)
print("STEP 1: DATA LOADING")
print("=" * 60)

print(f"\nDataset Shape (rows x columns): {df.shape}")

print(f"\nColumn Names:")
for col in df.columns:
    print(f"  - {col}")

print(f"\nFirst 5 rows:")
print(df.head())

print(f"\nData Types:")
print(df.dtypes)

print(f"\nBasic Info:")
df.info()
