import pandas as pd
from pathlib import Path

DATA_DIR = Path("data")

print("=" * 60)
print("ZOMATO CAPSTONE - DATA QUALITY ASSESSMENT")
print("=" * 60)

for file in sorted(DATA_DIR.glob("*.csv")):

    df = pd.read_csv(file)

    print("\n" + "=" * 60)
    print("Dataset:", file.name)
    print("=" * 60)

    print("\nNumber of rows:", df.shape[0])
    print("Number of columns:", df.shape[1])

    print("\nColumn names:")
    print(df.columns.tolist())

    print("\nData types:")
    print(df.dtypes)

    print("\nMissing values:")
    print(df.isnull().sum())

    print("\nTotal missing values:")
    print(df.isnull().sum().sum())

    print("\nDuplicate rows:")
    print(df.duplicated().sum())

    print("\nStatistical summary:")
    print(df.describe(include="all").to_string())

print("\nData quality assessment completed.")
