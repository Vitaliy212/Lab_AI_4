import numpy as np
import matplotlib.pyplot as plt

x = np.array([8, 7, 6, 5, 4, 3])
y = np.array([2, 4, 6, 8, 10, 12])

# коефіцієнти
x_mean = np.mean(x)
y_mean = np.mean(y)

b1 = np.sum((x - x_mean)*(y - y_mean)) / np.sum((x - x_mean)**2)
b0 = y_mean - b1 * x_mean

print("b0 =", b0)
print("b1 =", b1)

# прогноз
y_pred = b0 + b1 * x

# графік
plt.scatter(x, y, label="Точки")
plt.plot(x, y_pred, label="Регресія")
plt.legend()
plt.grid()
plt.show()