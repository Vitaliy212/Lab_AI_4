import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import learning_curve

# data (твій варіант)
m = 100
X = np.linspace(-3, 3, m).reshape(-1, 1)
y = 2 * np.sin(X).ravel() + np.random.uniform(-0.5, 0.5, m)

def plot_learning(model, X, y, title):
    train_sizes, train_scores, val_scores = learning_curve(
        model, X, y, cv=5,
        train_sizes=np.linspace(0.1, 1.0, 10)
    )

    plt.plot(train_sizes, np.mean(train_scores, axis=1), label="train")
    plt.plot(train_sizes, np.mean(val_scores, axis=1), label="validation")
    plt.title(title)
    plt.legend()
    plt.show()

# linear
plot_learning(LinearRegression(), X, y, "Linear Regression")

# polynomial degree 2
poly = PolynomialFeatures(degree=2)
X_poly = poly.fit_transform(X)

plot_learning(LinearRegression(), X_poly, y, "Polynomial degree 2")