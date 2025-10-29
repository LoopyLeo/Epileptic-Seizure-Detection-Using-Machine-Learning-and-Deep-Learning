# src/evaluate.py

import os
import joblib
import pandas as pd
import numpy as np
from sklearn.metrics import roc_auc_score, matthews_corrcoef, cohen_kappa_score, confusion_matrix

# ------------------ CONFIG ------------------
MODEL_NAME = "xgboost_model.joblib"  # adjust if your filename is different
SAVED_DIR = "saved_models"
SUMMARY_PATH = os.path.join(SAVED_DIR, "summary.joblib")
TEST_DATA_DIR = "data"
X_TEST_FILE = os.path.join(TEST_DATA_DIR, "X_test.csv")
Y_TEST_FILE = os.path.join(TEST_DATA_DIR, "y_test.csv")
# --------------------------------------------

def clean_X_for_model(model, X):
    X = X.copy()

    # 1) drop columns like 'Unnamed: 0' that often come from CSV indices
    unnamed_mask = X.columns.str.contains(r'^Unnamed', regex=True)
    if unnamed_mask.any():
        dropped = X.columns[unnamed_mask].tolist()
        print("Dropping unnamed columns:", dropped)
        X = X.loc[:, ~unnamed_mask]

    # 2) drop fully empty columns
    empty_cols = [c for c in X.columns if X[c].isna().all()]
    if empty_cols:
        print("Dropping all-NaN columns:", empty_cols)
        X = X.drop(columns=empty_cols)

    # 3) strip whitespace from column names
    if any(c != c.strip() for c in X.columns):
        X.columns = X.columns.str.strip()
        print("Stripped whitespace from column names.")

    # 4) convert object dtype columns to numeric where possible
    obj_cols = X.select_dtypes(include=['object']).columns.tolist()
    if obj_cols:
        print("Attempting to coerce object columns to numeric:", obj_cols)
        for c in obj_cols:
            X[c] = pd.to_numeric(X[c].astype(str).str.strip(), errors='coerce')

    # 5) convert remaining non-numeric columns to category codes
    non_numeric = X.select_dtypes(exclude=[np.number, 'bool_']).columns.tolist()
    if non_numeric:
        print("Converting remaining non-numeric columns to category codes:", non_numeric)
        for c in non_numeric:
            X[c] = X[c].astype('category').cat.codes
        X = X.apply(pd.to_numeric, errors='coerce')

    # 6) Remove columns that are still all-NaN after coercion
    still_empty = [c for c in X.columns if X[c].isna().all()]
    if still_empty:
        print("Dropping columns that became all-NaN after coercion:", still_empty)
        X = X.drop(columns=still_empty)

    # 7) Align columns with model if feature_names_in_ exists
    if hasattr(model, "feature_names_in_"):
        expected = list(model.feature_names_in_)
        missing = [c for c in expected if c not in X.columns]
        extra = [c for c in X.columns if c not in expected]
        if missing:
            raise ValueError(
                "Missing features required by the model: {}\n"
                "Columns present: {}\nExtra columns (ignored if not used): {}\n"
                "Make sure the test CSV uses the same feature names and preprocessing as training."
                .format(missing, list(X.columns), extra)
            )
        X = X[expected]
        if extra:
            print("Note: extra columns found in X_test and ignored:", extra)

    # final check: ensure all numeric
    non_numeric_after = [c for c in X.columns if not pd.api.types.is_numeric_dtype(X[c])]
    if non_numeric_after:
        raise ValueError("Some columns are still non-numeric after cleaning: {}".format(non_numeric_after))

    # fill any remaining NaNs
    X = X.fillna(0)
    return X

def compute_and_save_summary(model, X_test, y_test):
    X_test_clean = clean_X_for_model(model, X_test)

    # predictions
    y_pred = model.predict(X_test_clean)
    if hasattr(model, "predict_proba"):
        y_proba = model.predict_proba(X_test_clean)[:, 1]
    elif hasattr(model, "decision_function"):
        df = model.decision_function(X_test_clean)
        y_proba = 1 / (1 + np.exp(-df))
    else:
        y_proba = y_pred

    # compute metrics
    auc = float(roc_auc_score(y_test, y_proba)) if len(np.unique(y_test)) == 2 else None
    mcc = float(matthews_corrcoef(y_test, y_pred))
    kappa = float(cohen_kappa_score(y_test, y_pred))
    try:
        tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()
    except:
        tn = fp = fn = tp = None
    csi = float(tp / (tp + fp + fn)) if all(v is not None for v in (tp, fp, fn)) and (tp + fp + fn) > 0 else None

    summary = {
        os.path.splitext(MODEL_NAME)[0]: {
            "auc": auc,
            "mcc": mcc,
            "kappa": kappa,
            "csi": csi,
            "tp": int(tp) if tp is not None else None,
            "tn": int(tn) if tn is not None else None,
            "fp": int(fp) if fp is not None else None,
            "fn": int(fn) if fn is not None else None
        }
    }

    os.makedirs(SAVED_DIR, exist_ok=True)
    joblib.dump(summary, SUMMARY_PATH)
    print(f"Saved summary to {SUMMARY_PATH}")
    return summary

def main():
    # load model
    print("Loading model...")
    model = joblib.load(os.path.join(SAVED_DIR, MODEL_NAME))

    # load test data
    print("Loading test data...")
    if os.path.exists(X_TEST_FILE) and os.path.exists(Y_TEST_FILE):
        X_test = pd.read_csv(X_TEST_FILE)
        y_test = pd.read_csv(Y_TEST_FILE).squeeze()  # convert to Series
        print(f"Loaded X_test/y_test from {X_TEST_FILE} and {Y_TEST_FILE}")
    else:
        print("No suitable test data found in the 'data/' folder.")
        print("Put X_test.csv and y_test.csv into the data/ folder, or a single CSV with a 'target' or 'label' column.")
        return

    # compute summary
    print("Computing metrics...")
    compute_and_save_summary(model, X_test, y_test)
    print("Done.")

if __name__ == "__main__":
    main()
