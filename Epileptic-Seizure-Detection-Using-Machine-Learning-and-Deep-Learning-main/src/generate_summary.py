import joblib
import pandas as pd

s = joblib.load("saved_models/summary.joblib")
rows = []

for m, v in s.items():
    if not v:
        continue
    rows.append({
        'model': m,
        'auc': v.get('auc'),
        'mcc': v.get('mcc'),
        'kappa': v.get('kappa'),
        'csi': v.get('csi'),
        'tp': v.get('tp'),
        'tn': v.get('tn'),
        'fp': v.get('fp'),
        'fn': v.get('fn')
    })

pd.DataFrame(rows).to_csv("saved_models/results_summary.csv", index=False)
print("Saved saved_models/results_summary.csv")
