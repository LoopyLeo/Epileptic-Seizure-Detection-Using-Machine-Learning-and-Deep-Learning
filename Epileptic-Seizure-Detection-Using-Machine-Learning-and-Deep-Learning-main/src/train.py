# src/train.py
import sys, os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import os
import numpy as np
from config import PROCESSED_DIR, SAVED_DIR, RANDOM_SEED, BATCH_SIZE, EPOCHS
from src.models import train_xgboost, train_rf, train_tabnet, build_1dcnn
from src.utils import compute_metrics, plot_confusion, plot_roc
import joblib
import tensorflow as tf

os.makedirs(SAVED_DIR, exist_ok=True)

def load_processed():
    X_train = np.load(os.path.join(PROCESSED_DIR,'X_train.npy'))
    X_test = np.load(os.path.join(PROCESSED_DIR,'X_test.npy'))
    y_train = np.load(os.path.join(PROCESSED_DIR,'y_train.npy'))
    y_test = np.load(os.path.join(PROCESSED_DIR,'y_test.npy'))
    return X_train, X_test, y_train, y_test

def run_all():
    X_train, X_test, y_train, y_test = load_processed()
    print("Shapes:", X_train.shape, X_test.shape)

    # ---------- XGBoost ----------
    print("Training XGBoost...")
    xgb_model = train_xgboost(X_train, y_train)
    joblib.dump(xgb_model, os.path.join(SAVED_DIR,'xgboost_model.joblib'))
    xgb_probs = xgb_model.predict_proba(X_test)[:,1]
    xgb_metrics = compute_metrics(y_test, xgb_probs)
    print("XGBoost AUC:", xgb_metrics['auc'])
    plot_confusion(y_test, (xgb_probs>=0.5).astype(int), title='XGBoost Confusion')
    plot_roc(y_test, xgb_probs, title='XGBoost ROC')

    # ---------- Random Forest ----------
    print("Training Random Forest...")
    rf_model = train_rf(X_train, y_train)
    joblib.dump(rf_model, os.path.join(SAVED_DIR,'rf_model.joblib'))
    rf_probs = rf_model.predict_proba(X_test)[:,1]
    rf_metrics = compute_metrics(y_test, rf_probs)
    print("RF AUC:", rf_metrics['auc'])
    plot_confusion(y_test, (rf_probs>=0.5).astype(int), title='RF Confusion')
    plot_roc(y_test, rf_probs, title='RF ROC')

    # ---------- TabNet ----------
    print("Training TabNet (this may take longer)...")
    try:
        tabnet_model = train_tabnet(X_train.astype(np.float32), y_train.astype(np.int64), X_valid=None, y_valid=None, max_epochs=50)
        tabnet_model.save_model(os.path.join(SAVED_DIR,'tabnet'))
        tabnet_preds = tabnet_model.predict_proba(X_test.astype(np.float32))[:,1]
        tabnet_metrics = compute_metrics(y_test, tabnet_preds)
        print("TabNet AUC:", tabnet_metrics['auc'])
        plot_confusion(y_test, (tabnet_preds>=0.5).astype(int), title='TabNet Confusion')
        plot_roc(y_test, tabnet_preds, title='TabNet ROC')
    except Exception as e:
        print("TabNet training failed:", e)

    # ---------- 1D-CNN ----------
    print("Training 1D-CNN...")
    tf.random.set_seed(RANDOM_SEED)
    model = build_1dcnn(input_shape=X_train.shape[1])
    history = model.fit(X_train, y_train, validation_split=0.1, epochs=EPOCHS, batch_size=BATCH_SIZE)
    model.save(os.path.join(SAVED_DIR,'cnn_model.h5'))
    cnn_probs = model.predict(X_test).ravel()
    cnn_metrics = compute_metrics(y_test, cnn_probs)
    print("CNN AUC:", cnn_metrics['auc'])
    plot_confusion(y_test, (cnn_probs>=0.5).astype(int), title='1D-CNN Confusion')
    plot_roc(y_test, cnn_probs, title='1D-CNN ROC')

    # save summary
    summary = {
        'xgb': xgb_metrics,
        'rf': rf_metrics,
        'tabnet': tabnet_metrics if 'tabnet_metrics' in locals() else None,
        'cnn': cnn_metrics
    }
    joblib.dump(summary, os.path.join(SAVED_DIR,'summary.joblib'))
    print("All training finished. Models and summary saved to", SAVED_DIR)

if __name__ == "__main__":
    run_all()
