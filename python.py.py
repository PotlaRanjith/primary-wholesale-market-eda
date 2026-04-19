import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Load dataset
df = pd.read_csv("primary_wholesale_market.csv")

# -------------------------------
# 1. Basic Info
# -------------------------------
print("Shape of dataset:", df.shape)
print("\nFirst 5 rows:\n", df.head())
print("\nSummary:\n", df.describe())

# -------------------------------
# 2. Data Cleaning
# -------------------------------
df.drop_duplicates(inplace=True)

for col in ['market_name', 'district', 'state']:
    if col in df.columns:
        df[col] = df[col].str.strip().str.title()

# Fill numeric missing values
num_cols = df.select_dtypes(include=np.number).columns
df[num_cols] = df[num_cols].fillna(df[num_cols].median())

# Remove null market names
df = df[df['market_name'].notna()]

# -------------------------------
# 3. EDA Analysis
# -------------------------------
state_count = df.groupby('state')['market_name'].count().sort_values(ascending=False)
district_count = df.groupby('district')['market_name'].count().sort_values(ascending=False)

print("\nTop 10 States:\n", state_count.head(10))

# -------------------------------
# 4. Visualization
# -------------------------------

# Bar Chart (Top 10 States)
plt.figure()
state_count.head(10).plot(kind='barh')
plt.title("Top 10 States by Markets")
plt.xlabel("Number of Markets")
plt.ylabel("States")
plt.show()

# Pie Chart
plt.figure()
state_count.head(5).plot(kind='pie', autopct='%1.1f%%')
plt.title("Top 5 State Share")
plt.ylabel("")
plt.show()

# -------------------------------
# 5. Heatmap (if numeric data exists)
# -------------------------------
if len(num_cols) > 1:
    plt.figure()
    sns.heatmap(df[num_cols].corr(), annot=True)
    plt.title("Correlation Heatmap")
    plt.show()

# -------------------------------
# 6. Summary Stats
# -------------------------------
print("\nTotal Markets:", len(df))
print("States Covered:", df['state'].nunique())
print("Districts Covered:", df['district'].nunique())