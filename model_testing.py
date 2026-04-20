import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import joblib
model = joblib.load("model/linear_model.pkl")
X_test = np.load("preprocessed_test/X_test.npy")
y_test = np.load("preprocessed_test/y_test.npy")
y_pred = model.predict(X_test)
mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_pred)
print(f"MAE:  {mae:.3f}")
print(f"MSE:  {mse:.3f}")
print(f"RMSE: {rmse:.3f}")
print(f"R^2:  {r2:.3f}")
