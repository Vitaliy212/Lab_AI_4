import numpy as np
from sklearn import linear_model
import sklearn.metrics as sm
from sklearn.preprocessing import PolynomialFeatures

# data
data = np.loadtxt('data_multivar_regr.txt', delimiter=',')
X, y = data[:, :-1], data[:, -1]

# split
num_training = int(0.8 * len(X))
X_train, y_train = X[:num_training], y[:num_training]
X_test, y_test = X[num_training:], y[num_training:]

# linear model
lin_reg = linear_model.LinearRegression()
lin_reg.fit(X_train, y_train)
y_pred = lin_reg.predict(X_test)

print("LINEAR R2:", sm.r2_score(y_test, y_pred))

# polynomial
poly = PolynomialFeatures(degree=10)
X_train_poly = poly.fit_transform(X_train)
X_test_poly = poly.transform(X_test)

poly_model = linear_model.LinearRegression()
poly_model.fit(X_train_poly, y_train)

y_poly_pred = poly_model.predict(X_test_poly)

print("POLY R2:", sm.r2_score(y_test, y_poly_pred))

# datapoint prediction
datapoint = [[7.75, 6.35, 5.56]]
poly_dp = poly.transform(datapoint)

print("Linear:", lin_reg.predict(datapoint))
print("Polynomial:", poly_model.predict(poly_dp))