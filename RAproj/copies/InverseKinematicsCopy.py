# -*- coding: utf-8 -*-
"""
Created on Mon Jun 23 11:04:20 2025

@author: PC410-User
"""

import numpy as np
import matplotlib.pyplot as plt

l1, l2, l3 = 5, 4, 3

def inverse_kinematics(x_target, y_target, phi_deg):
    phi = np.radians(phi_deg)
    
    # Wrist position
    wx = x_target - l3 * np.cos(phi)
    wy = y_target - l3 * np.sin(phi)
    
    # Distance from base to wrist
    D = np.hypot(wx, wy)

    # Check reachability
    if D > (l1 + l2):
        raise ValueError("Target is out of reach.")

    # Law of cosines
    cos_theta2 = (D**2 - l1**2 - l2**2) / (2 * l1 * l2)
    sin_theta2 = np.sqrt(1 - cos_theta2**2)  # Elbow-down
    theta2 = np.arctan2(sin_theta2, cos_theta2)

    # θ1 using geometry
    k1 = l1 + l2 * np.cos(theta2)
    k2 = l2 * np.sin(theta2)
    theta1 = np.arctan2(wy, wx) - np.arctan2(k2, k1)

    # θ3 for desired orientation
    theta3 = phi - theta1 - theta2

    return np.degrees(theta1), np.degrees(theta2), np.degrees(theta3)

    # Example target (user input)
x_target, y_target = 8, 2
phi_deg = 0  # end effector orientation in degrees

theta1, theta2, theta3 = inverse_kinematics(x_target, y_target, phi_deg)

# Convert to radians for plotting
t1 = np.radians(theta1)
t2 = np.radians(theta2)
t3 = np.radians(theta3)

# Forward Kinematics (same as before)
x0, y0 = 0, 0
x1 = x0 + l1 * np.cos(t1)
y1 = y0 + l1 * np.sin(t1)
x2 = x1 + l2 * np.cos(t1 + t2)
y2 = y1 + l2 * np.sin(t1 + t2)
x3 = x2 + l3 * np.cos(t1 + t2 + t3)
y3 = y2 + l3 * np.sin(t1 + t2 + t3)

x = [x0, x1, x2, x3]
y = [y0, y1, y2, y3]

plt.plot(x, y, '-o', linewidth=3)
plt.xlim(-15, 15)
plt.ylim(-15, 15)
plt.gca().set_aspect('equal', adjustable='box')
plt.title("3-Joint Robot Arm - Inverse Kinematics")
plt.grid(True)
plt.show()
