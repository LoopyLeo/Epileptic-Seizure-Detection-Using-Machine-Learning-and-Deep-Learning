import joblib, pandas as pd

# Load model
m = joblib.load("saved_models/xgboost_model.joblib")
print("model has feature_names_in_:", getattr(m, "feature_names_in_", None))

# Load test data
df = pd.read_csv("data/X_test.csv")
print("X_test columns and dtypes:")
print(df.dtypes)
print(df.columns.tolist())
