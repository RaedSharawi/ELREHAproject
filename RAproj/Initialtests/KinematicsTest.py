# -*- coding: utf-8 -*-
"""
Created on Wed Jun 18 14:53:12 2025

@author: PC410-User
"""

import numpy as np
import matplotlib.pyplot as plt

# Constants
arm_length = 75  # each arm segment length
deg_to_rad = np.pi / 180
rad_to_deg = 180 / np.pi

# Inverse kinematics-based movement function
def move_to_pos(x, y, z, grip_angle):
    base_angle = np.arctan2(y, x) * rad_to_deg
    l = np.sqrt(x**2 + y**2)
    h = np.sqrt(l**2 + z**2)

    phi = np.arctan2(z, l) * rad_to_deg
    theta = np.arccos((h / 2) / arm_length) * rad_to_deg

    a1 = phi + theta
    a2 = phi - theta

    return base_angle, a1, a2, grip_angle

# Convert angles to servo microseconds (emulated)
def angle_to_microseconds(angle):
    return 460 + ((2400 - 460) / 180.0) * angle

# Forward kinematics for visualization
def forward_kinematics(base_deg, a1_deg, a2_deg):
    # Base rotation just rotates the arm in XY plane
    base_rad = base_deg * deg_to_rad
    a1_rad = a1_deg * deg_to_rad
    a2_rad = a2_deg * deg_to_rad

    # Joint 1
    x1 = arm_length * np.cos(a1_rad)
    z1 = arm_length * np.sin(a1_rad)

    # Joint 2
    x2 = x1 + arm_length * np.cos(a2_rad)
    z2 = z1 + arm_length * np.sin(a2_rad)

    # Rotate in XY based on base angle
    x = x2 * np.cos(base_rad)
    y = x2 * np.sin(base_rad)

    return [0, x1, x2], [0, 0, y], [0, z1, z2]

# Simulate motion path
xs = np.linspace(55, 130, 100)
positions = []

for x in xs:
    b, a1, a2, g = move_to_pos(x, 0, 75, 67)
    positions.append(forward_kinematics(b, a1, a2))

# Plot the path
fig = plt.figure()
ax = fig.add_subplot(111, projection='3d')

for pos in positions:
    x_vals, y_vals, z_vals = pos
    ax.plot(x_vals, y_vals, z_vals, color='blue', alpha=0.3)
    ax.scatter(x_vals[-1], y_vals[-1], z_vals[-1], color='red')

ax.set_xlabel('X')
ax.set_ylabel('Y')
ax.set_zlabel('Z')
ax.set_title('Robotic Arm Motion Simulation')
plt.show()
