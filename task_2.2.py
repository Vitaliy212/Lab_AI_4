import numpy as np
from sklearn import linear_model
import sklearn.metrics as sm
import matplotlib.pyplot as plt

input_file = 'data_regr_1.txt'  # ← зміни під свій варіант

data = np.loadtxt(input_file, delimiter=',')
X, y = data[:, :-1], data[:, -1]

# split
num_training = int(0.8 * len(X))
X_train, y_train = X[:num_training], y[:num_training]
X_test, y_test = X[num_training:], y[num_training:]

# model
regressor = linear_model.LinearRegression()
regressor.fit(X_train, y_train)

y_pred = regressor.predict(X_test)

# plot
plt.scatter(X_test, y_test, color='green')
plt.plot(X_test, y_pred, color='black')
plt.show()

# metrics
print("MAE:", sm.mean_absolute_error(y_test, y_pred))
print("MSE:", sm.mean_squared_error(y_test, y_pred))
print("R2:", sm.r2_score(y_test, y_pred))