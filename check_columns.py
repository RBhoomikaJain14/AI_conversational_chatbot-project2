import pandas as pd

df = pd.read_csv("data/customer_support.csv")

print("COLUMN NAMES:")
print(df.columns.tolist())

print("\nFirst rows:")
print(df.head())