import numpy as np
from sklearn.linear_model import LinearRegression
import joblib
X_train = np.load("preprocessed_train/X_train.npy")
y_train = np.load("preprocessed_train/y_train.npy")
model = LinearRegression()
model.fit(X_train, y_train)
joblib.dump(model, "model/linear_model.pkl")
print("R^2 score on train: {:.3f}".format(model.score(X_train, y_train)))
