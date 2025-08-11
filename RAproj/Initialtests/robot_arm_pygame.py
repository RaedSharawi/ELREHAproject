
import pygame
import numpy as np
import sys


pygame.init()

# Screen dimensions
WIDTH, HEIGHT = 800, 800
CENTER = WIDTH // 2, HEIGHT // 2
SCALE = 40  # Scale for converting units to pixels

# Colors
WHITE = (255, 255, 255)
BLACK = (0, 0, 0)
ARM_COLOR = (0, 128, 255)


l1, l2, l3 = 5, 4, 3  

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

def draw_arm(screen, joints):
    screen.fill(WHITE)
    # Convert to pygame coordinates
    def to_screen(pos):
        return int(CENTER[0] + pos[0] * SCALE), int(CENTER[1] - pos[1] * SCALE)
    for i in range(len(joints) - 1):
        p1 = to_screen(joints[i])
        p2 = to_screen(joints[i + 1])
        pygame.draw.line(screen, ARM_COLOR, p1, p2, 5)
        pygame.draw.circle(screen, BLACK, p1, 6)
    pygame.draw.circle(screen, BLACK, to_screen(joints[-1]), 6)
    pygame.display.flip()

def main():
    screen = pygame.display.set_mode((WIDTH, HEIGHT))
    pygame.display.set_caption("3-Joint Robot Arm (Pygame)")

    running = True
    clock = pygame.time.Clock()

    while running:
        try:
            print("\nEnter target coordinates and angle (x y phi), or type 'exit':")
            user_input = input("> ")
            if user_input.lower() == 'exit':
                running = False
                break
            parts = user_input.strip().split()
            if len(parts) != 3:
                print("Please enter exactly 3 values.")
                continue
            x, y, phi = map(float, parts)
            theta1, theta2, theta3 = inverse_kinematics(x, y, phi, elbow_up=True)
            joints = forward_kinematics(theta1, theta2, theta3)
            draw_arm(screen, joints)
        except ValueError as e:
            print("Error:", e)
        except Exception as e:
            print("Unexpected error:", e)
            break
        clock.tick(30)

    pygame.quit()
    sys.exit()

if __name__ == "__main__":
    main()
