# File: check_parquet_columns.py
import pandas as pd

parquet_path = r"C:\Users\hp\Downloads\complaint_embeddings.parquet"  # ← change if path is different

try:
    df = pd.read_parquet(parquet_path)
    print("Columns in the parquet file:")
    print(df.columns.tolist())
    print("\nFirst 3 rows (preview):")
    print(df.head(3))
except Exception as e:
    print("Error reading parquet:", str(e))
   