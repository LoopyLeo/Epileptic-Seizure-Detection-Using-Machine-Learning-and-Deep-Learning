# src/data_loader.py
import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from config import RAW_DIR, PROCESSED_DIR, RANDOM_SEED, TEST_SIZE


def load_raw(path=None):
    if path is None:
        path = os.path.join(RAW_DIR, "epileptic-seizure-recognition.csv")
    df = pd.read_csv(path)
    return df

def prepare_binary(df):
    # Paper: classes 2-5 -> 0, class 1 -> 1
    # In Kaggle dataset there may be column 'y' or 'class' â€” adapt if needed
    if 'y' in df.columns:
        label_col = 'y'
    elif 'class' in df.columns:
        label_col = 'class'
    else:
        raise ValueError("Expecting column 'y' or 'class' in CSV")
    df = df.copy()
    df['label'] = df[label_col].apply(lambda x: 1 if x == 1 else 0)
    # drop original label columns except for features
    drop_cols = [label_col]
    # sometimes there's 'Unnamed: 0' index column
    drop_cols += [c for c in df.columns if 'Unnamed' in c]
    df = df.drop(columns=[c for c in drop_cols if c in df.columns])
    return df

def split_and_scale(df, test_size=TEST_SIZE, random_state=RANDOM_SEED):
    X = df.drop(columns=['label']).values
    y = df['label'].values
    # scale
    scaler = StandardScaler()
    X = scaler.fit_transform(X)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y)
    # save scaler & processed
    os.makedirs(PROCESSED_DIR, exist_ok=True)
    np.save(os.path.join(PROCESSED_DIR, "X_train.npy"), X_train)
    np.save(os.path.join(PROCESSED_DIR, "X_test.npy"), X_test)
    np.save(os.path.join(PROCESSED_DIR, "y_train.npy"), y_train)
    np.save(os.path.join(PROCESSED_DIR, "y_test.npy"), y_test)
    # save scaler as CSV mean/var
    pd.DataFrame({'mean':scaler.mean_, 'scale':scaler.scale_}).to_csv(os.path.join(PROCESSED_DIR,"scaler.csv"), index=False)
    return X_train, X_test, y_train, y_test, scaler

if __name__ == "__main__":
    df = load_raw()
    df2 = prepare_binary(df)
    split_and_scale(df2)
    print("Preprocessing done. Files saved to", PROCESSED_DIR)
 
