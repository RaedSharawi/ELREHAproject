# -*- coding: utf-8 -*-
"""
Created on Tue Jun 24 13:57:21 2025

@author: PC410-User
"""

import pygame
import numpy as np
import sys

pygame.init()

# Constants
WIDTH, HEIGHT = 800, 800
CENTER = WIDTH // 2, HEIGHT // 2
SCALE = 40
WHITE = (255, 255, 255)
BLACK = (0, 0, 0)
ARM_COLOR = (0, 128, 255)
BOX_COLOR = (200, 200, 200)
ERROR_COLOR = (255, 0, 0)
FONT = pygame.font.SysFont("arial", 24)

# Robot parameters with realistic constraints
l1, l2, l3 = 5, 4, 3  # Link lengths

# Joint limits in degrees (convert to radians when needed)
JOINT_LIMITS = [
    (-90, 90),   # Joint 1 (base) rotation range
    (0, 135),    # Joint 2 (shoulder) range
    (-90, 90)    # Joint 3 (wrist) range
]

MAX_REACH = l1 + l2 + l3  # Maximum reachable distance

def inverse_kinematics(x_target, y_target, phi_deg, elbow_up=True):
    """Returns joint angles in degrees with constraint checking"""
    phi = np.radians(phi_deg)
    
    # 1. Workspace validation
    target_dist = np.hypot(x_target, y_target)
    if target_dist > MAX_REACH:
        raise ValueError(f"Target too far (max reach: {MAX_REACH:.1f} units)")
    if target_dist < abs(l1 - l2) - l3:  # Minimum reach
        raise ValueError("Target too close to base")
    
    # 2. Calculate IK
    wx = x_target - l3 * np.cos(phi)
    wy = y_target - l3 * np.sin(phi)
    D = np.hypot(wx, wy)
    
    cos_theta2 = (D**2 - l1**2 - l2**2) / (2 * l1 * l2)
    cos_theta2 = np.clip(cos_theta2, -1, 1)  # Numerical stability
    theta2 = np.arccos(cos_theta2)
    if not elbow_up:
        theta2 = -theta2
    
    k1 = l1 + l2 * np.cos(theta2)
    k2 = l2 * np.sin(theta2)
    theta1 = np.arctan2(wy, wx) - np.arctan2(k2, k1)
    theta3 = phi - theta1 - theta2
    
    # Convert to degrees and apply joint limits
    theta1_deg = np.degrees(theta1)
    theta2_deg = np.degrees(theta2)
    theta3_deg = np.degrees(theta3)
    
    # 3. Joint limit enforcement
    if not (JOINT_LIMITS[0][0] <= theta1_deg <= JOINT_LIMITS[0][1]):
        raise ValueError(f"Joint 1 angle {theta1_deg:.1f}° out of range")
    if not (JOINT_LIMITS[1][0] <= theta2_deg <= JOINT_LIMITS[1][1]):
        raise ValueError(f"Joint 2 angle {theta2_deg:.1f}° out of range")
    if not (JOINT_LIMITS[2][0] <= theta3_deg <= JOINT_LIMITS[2][1]):
        raise ValueError(f"Joint 3 angle {theta3_deg:.1f}° out of range")
    
    return theta1_deg, theta2_deg, theta3_deg

def forward_kinematics(theta1, theta2, theta3):
    """Returns joint positions with constraint checking"""
    # Convert angles to radians
    t1 = np.radians(np.clip(theta1, *JOINT_LIMITS[0]))
    t2 = np.radians(np.clip(theta2, *JOINT_LIMITS[1]))
    t3 = np.radians(np.clip(theta3, *JOINT_LIMITS[2]))
    
    # FK calculations
    x0, y0 = 0, 0
    x1 = x0 + l1 * np.cos(t1)
    y1 = y0 + l1 * np.sin(t1)
    x2 = x1 + l2 * np.cos(t1 + t2)
    y2 = y1 + l2 * np.sin(t1 + t2)
    x3 = x2 + l3 * np.cos(t1 + t2 + t3)
    y3 = y2 + l3 * np.sin(t1 + t2 + t3)
    
    return [(x0, y0), (x1, y1), (x2, y2), (x3, y3)]

def draw_arm(screen, joints, error=None):
    """Draws the arm with error messages"""
    screen.fill(WHITE)
    
    def to_screen(pos):
        return int(CENTER[0] + pos[0] * SCALE), int(CENTER[1] - pos[1] * SCALE)
    
    # Draw reachable workspace boundary
    pygame.draw.circle(screen, (200, 200, 200), CENTER, int(MAX_REACH * SCALE), 1)
    
    # Draw arm segments
    for i in range(len(joints) - 1):
        p1 = to_screen(joints[i])
        p2 = to_screen(joints[i + 1])
        pygame.draw.line(screen, ARM_COLOR, p1, p2, 5)
        pygame.draw.circle(screen, BLACK, p1, 6)
    pygame.draw.circle(screen, BLACK, to_screen(joints[-1]), 6)
    
    # Display error message if any
    if error:
        error_text = FONT.render(f"Error: {error}", True, ERROR_COLOR)
        screen.blit(error_text, (20, 20))

def draw_input_box(screen, text):
    pygame.draw.rect(screen, BOX_COLOR, (20, HEIGHT - 60, 400, 40))
    txt_surface = FONT.render("Enter x y phi: " + text, True, BLACK)
    screen.blit(txt_surface, (30, HEIGHT - 52))

def main():
    screen = pygame.display.set_mode((WIDTH, HEIGHT))
    pygame.display.set_caption("3-Joint Robot Arm with Physical Constraints")
    clock = pygame.time.Clock()
    
    input_text = ""
    joints = forward_kinematics(30, 45, -20)  # Initial pose within limits
    current_error = None
    
    running = True
    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_RETURN:
                    try:
                        parts = input_text.strip().split()
                        if len(parts) == 3:
                            x, y, phi = map(float, parts)
                            theta1, theta2, theta3 = inverse_kinematics(x, y, phi)
                            joints = forward_kinematics(theta1, theta2, theta3)
                            current_error = None
                            print(f"Moved to: θ1={theta1:.1f}°, θ2={theta2:.1f}°, θ3={theta3:.1f}°")
                        else:
                            current_error = "Enter exactly 3 values (x y phi)"
                    except ValueError as e:
                        current_error = str(e)
                        print("Movement failed:", e)
                    input_text = ""
                elif event.key == pygame.K_BACKSPACE:
                    input_text = input_text[:-1]
                else:
                    input_text += event.unicode
        
        draw_arm(screen, joints, current_error)
        draw_input_box(screen, input_text)
        pygame.display.flip()
        clock.tick(30)
    
    pygame.quit()
    sys.exit()

if __name__ == "__main__":
    main()