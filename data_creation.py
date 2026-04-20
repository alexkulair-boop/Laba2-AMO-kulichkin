import os
import numpy as np
import pandas as pd
np.random.seed(42)
train_size = 200
test_size = 50
def generate_temperature_data(days, anomaly_prob=0.05):
    time = np.arange(days)
    trend = 0.05 * time
    seasonal = 10 * np.sin(2 * np.pi * time / 30)
    noise = np.random.normal(0, 1, days)
    temp = 20 + trend + seasonal + noise
    anomaly_mask = np.random.random(days) < anomaly_prob
    temp[anomaly_mask] += np.random.uniform(15, 25, size=np.sum(anomaly_mask))
    return temp
os.makedirs("train", exist_ok=True)
os.makedirs("test", exist_ok=True)
for i in range(3):
    days = train_size
    temp_data = generate_temperature_data(days, anomaly_prob=0.1)
    df = pd.DataFrame({"day": np.arange(days), "temperature": temp_data})
    df.to_csv(f"train/data_{i+1}.csv", index=False)
for i in range(3):
    days = test_size
    temp_data = generate_temperature_data(days, anomaly_prob=0.05)
    df = pd.DataFrame({"day": np.arange(days), "temperature": temp_data})
    df.to_csv(f"test/data_{i+1}.csv", index=False)
