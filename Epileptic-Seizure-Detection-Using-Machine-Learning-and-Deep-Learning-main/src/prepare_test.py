# src/prepare_test.py
import os
import glob
import pandas as pd
from sklearn.model_selection import train_test_split
import numpy as np

DATA_DIR = "data"
os.makedirs(DATA_DIR, exist_ok=True)

def find_full_dataset():
    csvs = glob.glob(os.path.join(DATA_DIR, "*.csv"))
    # prefer obvious full-dataset names
    priority = ["dataset.csv", "data.csv", "full.csv"]
    for p in priority:
        path = os.path.join(DATA_DIR, p)
        if path in csvs:
            return path
    # otherwise return first csv that is not X_test/y_test/test.csv
    for c in csvs:
        name = os.path.basename(c).lower()
        if name in ("x_test.csv","y_test.csv","test.csv"):
            continue
        return c
    return None

def has_target_column(df):
    for t in ("target","label","y"):
        if t in df.columns:
            return t
    return None

def main():
    # if X_test & y_test already exist, do nothing
    x_test_path = os.path.join(DATA_DIR, "X_test.csv")
    y_test_path = os.path.join(DATA_DIR, "y_test.csv")
    if os.path.exists(x_test_path) and os.path.exists(y_test_path):
        print("X_test.csv and y_test.csv already exist in data/. Nothing to do.")
        return

    # try to find explicit X_full and y_full
    x_full = os.path.join(DATA_DIR, "X_full.csv")
    y_full = os.path.join(DATA_DIR, "y_full.csv")
    if os.path.exists(x_full) and os.path.exists(y_full):
        print("Found X_full.csv and y_full.csv — creating test split (20%).")
        X = pd.read_csv(x_full)
        y = pd.read_csv(y_full).squeeze()
        _, X_test, _, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y if len(np.unique(y))==2 else None)
        X_test.to_csv(x_test_path, index=False)
        pd.Series(y_test).to_csv(y_test_path, index=False, header=True)
        print(f"Wrote {x_test_path} and {y_test_path}")
        return

    # try to find a single CSV with target column
    full = find_full_dataset()
    if full:
        print(f"Found candidate dataset: {full}")
        df = pd.read_csv(full)
        target = has_target_column(df)
        if target:
            print(f"Detected target column '{target}'. Splitting 80/20.")
            X = df.drop(columns=[target])
            y = df[target].squeeze()
            _, X_test, _, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y if len(np.unique(y))==2 else None)
            X_test.to_csv(x_test_path, index=False)
            pd.Series(y_test).to_csv(y_test_path, index=False, header=True)
            print(f"Wrote {x_test_path} and {y_test_path}")
            return
        else:
            print(f"No target column ('target','label','y') found in {full}.")
    else:
        print("No CSV dataset found in data/ to split.")

    # final fallback: instruct user
    print("\nAction required:")
    print("- Place a CSV in the data/ folder with a target column named one of: target, label, y")
    print("- OR place X_full.csv and y_full.csv in data/ so this script can create a test split.")
    print("- After that run: python -m src.evaluate")

if __name__ == "__main__":
    main()
