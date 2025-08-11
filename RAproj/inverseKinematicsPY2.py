# -*- coding: utf-8 -*-
"""
Created on Mon Jun 23 14:01:55 2025

@author: PC410-User
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

# Link lengths
l1, l2, l3 = 5, 4, 3

history = []

def inverse_kinematics(x_target, y_target, phi_deg, elbow_up=True):
    phi = np.radians(phi_deg)

    # Wrist position
    wx = x_target - l3 * np.cos(phi)
    wy = y_target - l3 * np.sin(phi)

    # Distance to wrist point
    D = np.hypot(wx, wy)
    if D > l1 + l2:
        raise ValueError("Target is out of reach")

    # Law of cosines for theta2
    cos_theta2 = (D**2 - l1**2 - l2**2) / (2 * l1 * l2)
    cos_theta2 = np.clip(cos_theta2, -1, 1)  # safety
    sin_theta2 = np.sqrt(1 - cos_theta2**2)
    if elbow_up:
        sin_theta2 = -sin_theta2
    theta2 = np.arctan2(sin_theta2, cos_theta2)

    # Theta1
    k1 = l1 + l2 * np.cos(theta2)
    k2 = l2 * np.sin(theta2)
    theta1 = np.arctan2(wy, wx) - np.arctan2(k2, k1)

    # Theta3
    theta3 = phi - theta1 - theta2

    return np.degrees(theta1), np.degrees(theta2), np.degrees(theta3)


def forward_kinematics(theta1, theta2, theta3):
    # Convert to radians
    t1 = np.radians(theta1)
    t2 = np.radians(theta2)
    t3 = np.radians(theta3)

    x0, y0 = 0, 0
    x1 = x0 + l1 * np.cos(t1)
    y1 = y0 + l1 * np.sin(t1)
    x2 = x1 + l2 * np.cos(t1 + t2)
    y2 = y1 + l2 * np.sin(t1 + t2)
    x3 = x2 + l3 * np.cos(t1 + t2 + t3)
    y3 = y2 + l3 * np.sin(t1 + t2 + t3)

    return [(x0, y0), (x1, y1), (x2, y2), (x3, y3)]


# === USER INPUT ===
try:
    x_input = float(input("Enter target X coordinate: "))
    y_input = float(input("Enter target Y coordinate: "))
    phi_input = float(input("Enter end effector orientation (in degrees): "))
    elbow_choice = input("Use elbow-up configuration? (y/n): ").lower()
    elbow_up = True if elbow_choice == 'y' else False

    # Inverse Kinematics to get angles
    theta1, theta2, theta3 = inverse_kinematics(x_input, y_input, phi_input, elbow_up=elbow_up)

    # Store FK result for this configuration
    joint_positions = forward_kinematics(theta1, theta2, theta3)
    history.append(joint_positions)

    print(f"\nCalculated Angles:")
    print(f"  θ1 = {theta1:.2f}°")
    print(f"  θ2 = {theta2:.2f}°")
    print(f"  θ3 = {theta3:.2f}°")

except ValueError as e:
    print(f"[Error] {e}")
    exit()


if len(history) == 1:
    # Static plot if only one position
    joints = history[0]
    x = [p[0] for p in joints]
    y = [p[1] for p in joints]

    plt.plot(x, y, '-o', linewidth=3)
    plt.xlim(-15, 15)
    plt.ylim(-15, 15)
    plt.gca().set_aspect('equal')
    plt.title("3-Joint Robot Arm Position")
    plt.xlabel("X")
    plt.ylabel("Y")
    plt.grid(True)
    plt.show()

else:
    # Animate multiple positions
    fig, ax = plt.subplots()
    ax.set_xlim(-15, 15)
    ax.set_ylim(-15, 15)
    ax.set_aspect('equal')
    ax.grid(True)
    line, = ax.plot([], [], '-o', lw=3)
    trail_lines = []

    def init():
        line.set_data([], [])
        return line,

    def update(frame):
        joints = history[frame]
        x = [p[0] for p in joints]
        y = [p[1] for p in joints]
        line.set_data(x, y)

        # Trail from previous step
        if frame > 0:
            prev = history[frame-1]
            px = [p[0] for p in prev]
            py = [p[1] for p in prev]
            trail, = ax.plot(px, py, color='gray', linestyle='--', alpha=0.3)
            trail_lines.append(trail)

        return line,

    ani = FuncAnimation(fig, update, frames=len(history), init_func=init, blit=True, repeat=False)
    plt.title("3-Joint Robot Arm Movement (with Inverse Kinematics)")
    plt.xlabel("X")
    plt.ylabel("Y")
    plt.show()

