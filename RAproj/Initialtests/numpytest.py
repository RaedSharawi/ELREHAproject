# -*- coding: utf-8 -*-
"""
Created on Wed Jun 18 14:25:53 2025

@author: PC410-User
"""
import matplotlib.pyplot as plt
import numpy as np
a = np.array([1, 2, 3])
b = np.array([[1, 2, 3], [4, 5, 6]])
print(a.ndim)  # Output: 1
print(b.shape)  # Output: (2, 3)
print(a.dtype)  # Output: int64
c = a + a
print(c)  # Output: [2 4 6]

x = np.arange(0, 3 * np.pi, 0.1)
y = np.sin(x)
plt.plot(x, y)
plt.show()