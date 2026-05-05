import numpy as np
import matplotlib.pyplot as plt

x = np.array([0.1, 0.3, 0.4, 0.6, 0.7])
y = np.array([3.2, 3.0, 1.0, 1.8, 1.9])

coeffs = np.polyfit(x, y, 4)
p = np.poly1d(coeffs)

print("Поліном:")
print(p)

print("P(0.2) =", p(0.2))
print("P(0.5) =", p(0.5))

x_new = np.linspace(0.1, 0.7, 100)
y_new = p(x_new)

plt.scatter(x, y)
plt.plot(x_new, y_new)
plt.grid()
plt.show()