

import numpy as np
import matplotlib.pyplot as plt

# Link lengths
l1, l2, l3 = 5, 4, 3  # same as GeoGebra units

# Define angles (in degrees)
theta1 = 30
theta2 = 45
theta3 = -20

# Convert to radians
t1 = np.radians(theta1)
t2 = np.radians(theta2)
t3 = np.radians(theta3)

# Forward Kinematics
x0, y0 = 0, 0
x1 = x0 + l1 * np.cos(t1)
y1 = y0 + l1 * np.sin(t1)

x2 = x1 + l2 * np.cos(t1 + t2)
y2 = y1 + l2 * np.sin(t1 + t2)

x3 = x2 + l3 * np.cos(t1 + t2 + t3)
y3 = y2 + l3 * np.sin(t1 + t2 + t3)

# Plotting the arm
x = [x0, x1, x2, x3]
y = [y0, y1, y2, y3]

plt.plot(x, y, '-o', linewidth=3)
plt.xlim(-15, 15)
plt.ylim(-15, 15)
plt.gca().set_aspect('equal', adjustable='box')
plt.title("2D 3-Joint Robot Arm")
plt.xlabel("X")
plt.ylabel("Y")
plt.grid(True)
plt.show()
