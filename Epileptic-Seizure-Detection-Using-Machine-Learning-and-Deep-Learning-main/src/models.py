# src/models.py
import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
import xgboost as xgb

# TabNet imports (PyTorch TabNet)
from pytorch_tabnet.tab_model import TabNetClassifier
import torch
from tensorflow import keras
from tensorflow.keras import layers, models

def train_xgboost(X_train, y_train, X_val=None, y_val=None):
    params = {
        'learning_rate': 0.01,
        'max_depth': 8,
        'n_estimators': 1000,
        'alpha': 0
    }
    model = xgb.XGBClassifier(**params, use_label_encoder=False, eval_metric='logloss')
    model.fit(X_train, y_train)
    return model

def train_rf(X_train, y_train):
    model = RandomForestClassifier(n_estimators=1000, criterion='gini', random_state=42, n_jobs=-1)
    model.fit(X_train, y_train)
    return model

def train_tabnet(X_train, y_train, X_valid=None, y_valid=None, max_epochs=100):
    # TabNet expects numpy arrays
    clf = TabNetClassifier(verbose=0)
    if X_valid is None:
        clf.fit(X_train, y_train, max_epochs=max_epochs)
    else:
        clf.fit(X_train, y_train, eval_set=[(X_valid, y_valid)], patience=20, max_epochs=max_epochs)
    return clf

def build_1dcnn(input_shape):
    inputs = keras.Input(shape=(input_shape,))
    # reshape to (timesteps, channels) -> since data is flattened, treat features as time steps
    x = layers.Reshape((input_shape,1))(inputs)
    x = layers.Conv1D(32, kernel_size=2, activation='relu')(x)
    x = layers.MaxPooling1D(pool_size=2)(x)
    x = layers.Dropout(0.2)(x)
    x = layers.Conv1D(32, kernel_size=2, activation='relu')(x)
    x = layers.MaxPooling1D(pool_size=2)(x)
    x = layers.Conv1D(64, kernel_size=2, activation='relu')(x)
    x = layers.MaxPooling1D(pool_size=2)(x)
    x = layers.Conv1D(128, kernel_size=2, activation='relu')(x)
    x = layers.GlobalMaxPooling1D()(x)
    x = layers.Dense(64, activation='relu')(x)
    x = layers.Dropout(0.5)(x)
    outputs = layers.Dense(1, activation='sigmoid')(x)
    model = models.Model(inputs, outputs)
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=5e-4),
                  loss='binary_crossentropy',
                  metrics=['accuracy'])
    return model
