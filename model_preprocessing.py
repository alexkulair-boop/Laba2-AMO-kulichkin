import os
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
import joblib
train_files = [f"train/{f}" for f in os.listdir("train") if f.endswith(".csv")]
train_data_list = [pd.read_csv(f) for f in train_files]
X_train_raw = pd.concat(train_data_list, ignore_index=True)
X_train = X_train_raw[["day"]].copy()
X_train["sin_day"] = np.sin(2 * np.pi * X_train["day"] / 30)
X_train["cos_day"] = np.cos(2 * np.pi * X_train["day"] / 30)
X_train = X_train.values
y_train = X_train_raw["temperature"].values
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
os.makedirs("model", exist_ok=True)
joblib.dump(scaler, "model/scaler.pkl")
os.makedirs("preprocessed_train", exist_ok=True)
np.save("preprocessed_train/X_train.npy", X_train_scaled)
np.save("preprocessed_train/y_train.npy", y_train)
test_files = [f"test/{f}" for f in os.listdir("test") if f.endswith(".csv")]
test_data_list = [pd.read_csv(f) for f in test_files]
X_test_raw = pd.concat(test_data_list, ignore_index=True)
X_test = X_test_raw[["day"]].copy()
X_test["sin_day"] = np.sin(2 * np.pi * X_test["day"] / 30)
X_test["cos_day"] = np.cos(2 * np.pi * X_test["day"] / 30)
X_test = X_test.values
y_test = X_test_raw["temperature"].values
X_test_scaled = scaler.transform(X_test)
os.makedirs("preprocessed_test", exist_ok=True)
np.save("preprocessed_test/X_test.npy", X_test_scaled)
np.save("preprocessed_test/y_test.npy", y_test)
