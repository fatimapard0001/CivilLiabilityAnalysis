import pandas as pd
import numpy as np

# === Step 1: Load your data ===
# change the relative path for your side. 
df = pd.read_excel("/Users/user/Desktop/Civil_liability /venv/Rawdata.xlsx") 
df.columns = ["Year", "TownCode", "AverageClaim"]

# === Step 2: Remove outliers using IQR ===
Q1 = df["AverageClaim"].quantile(0.25)
Q3 = df["AverageClaim"].quantile(0.75)
IQR = Q3 - Q1

lower_bound = Q1 - 1.5 * IQR
upper_bound = Q3 + 1.5 * IQR

df_no_outliers = df[(df["AverageClaim"] >= lower_bound) & (df["AverageClaim"] <= upper_bound)]

print("Original size:", len(df))
print("After removing outliers:", len(df_no_outliers))

# === Step 3: Save cleaned data to a new file ===
df_no_outliers.to_excel("/Users/fatimapardesi/Desktop/Civil_liability /venv/no_outliers.xlsx", index=False)
print("Cleaned dataset saved as no_outliers.xlsx")

