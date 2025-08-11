
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation


l1, l2, l3 = 5, 4, 3

# Example target positions (x, y, phi) in degrees
targets = [
    (5, 5, 0),
    (6, 3, 30),
    (7, 1, 45),
    (4, 6, -20),
]

history = []

def inverse_kinematics(x_target, y_target, phi_deg, elbow_up=True):
    phi = np.radians(phi_deg)
    wx = x_target - l3 * np.cos(phi)
    wy = y_target - l3 * np.sin(phi)
    D = np.hypot(wx, wy)
    if D > l1 + l2:
        raise ValueError("Target is out of reach")

    cos_theta2 = (D**2 - l1**2 - l2**2) / (2 * l1 * l2)
    cos_theta2 = np.clip(cos_theta2, -1, 1)
    sin_theta2 = np.sqrt(1 - cos_theta2**2)
    if elbow_up:
        sin_theta2 = -sin_theta2
    theta2 = np.arctan2(sin_theta2, cos_theta2)

    k1 = l1 + l2 * np.cos(theta2)
    k2 = l2 * np.sin(theta2)
    theta1 = np.arctan2(wy, wx) - np.arctan2(k2, k1)
    theta3 = phi - theta1 - theta2
    return np.degrees(theta1), np.degrees(theta2), np.degrees(theta3)

def forward_kinematics(theta1, theta2, theta3):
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

# Preload test movements
for x, y, phi in targets:
    try:
        theta1, theta2, theta3 = inverse_kinematics(x, y, phi, elbow_up=True)
        history.append(forward_kinematics(theta1, theta2, theta3))
    except ValueError as e:
        print(f"Skipping target ({x}, {y}, {phi}): {e}")

# Plot or animate
if len(history) == 0:
    print("No valid positions to display.")
else:
    fig, ax = plt.subplots()
    ax.set_xlim(-15, 15)
    ax.set_ylim(-15, 15)
    ax.set_aspect('equal')
    ax.grid(True)
    line, = ax.plot([], [], '-o', lw=3)

    def init():
        line.set_data([], [])
        return line,

    def update(frame):
        joints = history[frame]
        x = [p[0] for p in joints]
        y = [p[1] for p in joints]
        line.set_data(x, y)
        return line,

    ani = FuncAnimation(fig, update, frames=len(history), init_func=init, blit=False, repeat=False)
    plt.title("3-Joint Robot Arm Movement")
    plt.xlabel("X")
    plt.ylabel("Y")
    plt.show()
