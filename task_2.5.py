import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score

# варіант 1 (можеш змінити)
m = 100
X = 6 * np.random.rand(m, 1) - 5
y = 0.5 * X**2 + X + 2 + np.random.randn(m, 1)

# linear
lin = LinearRegression()
lin.fit(X, y)
y_lin = lin.predict(X)

# polynomial
poly = PolynomialFeatures(degree=2)
X_poly = poly.fit_transform(X)

lin_poly = LinearRegression()
lin_poly.fit(X_poly, y)
y_poly = lin_poly.predict(X_poly)

# plot
plt.scatter(X, y)
plt.scatter(X, y_lin)
plt.scatter(X, y_poly)
plt.show()

print("R2 linear:", r2_score(y, y_lin))
print("R2 poly:", r2_score(y, y_poly))