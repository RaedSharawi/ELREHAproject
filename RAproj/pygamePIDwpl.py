# -*- coding: utf-8 -*-
"""
Created on Tue Jul  1 08:29:27 2025

@author: PC410-User
"""

import random
import pygame
import numpy as np
import sys
from pygame import gfxdraw
import matplotlib.pyplot as plt
import threading


pygame.init()

# Constants
WIDTH, HEIGHT = 900, 900
CENTER = WIDTH // 2, HEIGHT // 2
SCALE = 40
WHITE = (255, 255, 255)
BLACK = (0, 0, 0)
ARM_COLOR = (0, 128, 255)
BOX_COLOR = (200, 200, 200)
ERROR_COLOR = (255, 0, 0)
FONT = pygame.font.SysFont("arial", 24)

# Robot parameters
l1, l2, l3 = 5, 4, 3
JOINT_LIMITS = [(-90, 90), (0, 135), (-90, 90)]
MAX_REACH = l1 + l2 + l3

# Animation parameters
ANIMATION_SPEED = 1.5  # degrees per frame
ANIMATION_FRAMES = 30   # minimum frames per movement

class PID:
    def __init__(self, Kp=1.0, Ki=0.0, Kd=0.1):
        self.Kp = Kp
        self.Ki = Ki
        self.Kd = Kd
        self.integral = 0
        self.prev_error = 0

    def reset(self):
        self.integral = 0
        self.prev_error = 0

    def update(self, error, dt):
        self.integral += error * dt
        derivative = (error - self.prev_error) / dt if dt > 0 else 0
        self.prev_error = error

        return self.Kp * error + self.Ki * self.integral + self.Kd * derivative


class RobotArm:
    def __init__(self):
        self.current_angles = [30, 45, -20]  # Initial pose
        self.target_angles = [30, 45, -20]
        self.is_moving = False
        self.animation_progress = 0
        self.total_angle_change = 0
        self.pids = [PID(1.25, 0.06, 0.1) for _ in range(3)]
        self.error_history = [[] for _ in range(3)]  # One list per joint
        self.time_steps = []

        # For graphing
        self.live_plot_running = True
        self.plot_thread = threading.Thread(target=self.live_plot)
        self.plot_thread.start()
        
    def set_target(self, x, y, phi):
        try:
            error_range = 0.6  #our controlled error
            x_noisy = x + random.uniform(-error_range, error_range)
            y_noisy = y + random.uniform(-error_range, error_range)
            phi_noisy = phi + random.uniform(-2, 2)
            theta1, theta2, theta3 = inverse_kinematics(x_noisy, y_noisy, phi_noisy)
            self.target_angles = [theta1, theta2, theta3]
            self.start_angles = self.current_angles.copy()
            
            # Calculate total angular distance for animation
            self.total_angle_change = sum(
                abs(t - s) for t, s in zip(self.target_angles, self.start_angles)
            )
            self.animation_progress = 0
            self.is_moving = True
            return True
        except ValueError as e:
            return str(e)
    
    def update_position(self, dt=1/60):
        if not self.is_moving:
            return False

        done = True
        
        for i in range(3):
          error = self.target_angles[i] - self.current_angles[i]
          self.error_history[i].append(error)
          output = self.pids[i].update(error, dt)
        # Apply output as incremental angle adjustment
          self.current_angles[i] += output * dt  # speed scaled to time step
          
        self.time_steps.append(pygame.time.get_ticks() / 1000.0)

        # Check if still far from target
        if abs(error) > 0.5:  # within 0.5 degrees tolerance
            done = False

        if done:
            self.current_angles = self.target_angles.copy()
            self.is_moving = False
        for pid in self.pids:
            pid.reset()

            return True
        
    def live_plot(self):
        plt.ion()
        fig, ax = plt.subplots()
        lines = [ax.plot([], [], label=f"Joint {i+1}")[0] for i in range(3)]
        ax.set_ylim(-90, 90)
        ax.set_xlim(0, 10)
        ax.set_ylabel("Error (degrees)")
        ax.set_xlabel("Time (s)")
        ax.legend()

        while self.live_plot_running:
            if len(self.time_steps) > 2:
                for i in range(3):
                    lines[i].set_xdata(self.time_steps)
                    lines[i].set_ydata(self.error_history[i])
                    
                ax.relim()
                ax.autoscale_view()
                plt.pause(0.05)




    
    def get_joint_positions(self):
        return forward_kinematics(*self.current_angles)

def inverse_kinematics(x_target, y_target, phi_deg, elbow_up=True):
    #"""Same as before, returns angles in degrees"""
    phi = np.radians(phi_deg)
    
    # Workspace validation
    target_dist = np.hypot(x_target, y_target)
    if target_dist > MAX_REACH:
        raise ValueError(f"Target too far (max reach: {MAX_REACH:.1f} units)")
    if target_dist < abs(l1 - l2) - l3:
        raise ValueError("Target too close to base")
    
    # IK calculations
    wx = x_target - l3 * np.cos(phi)
    wy = y_target - l3 * np.sin(phi)
    D = np.hypot(wx, wy)
    
    cos_theta2 = (D**2 - l1**2 - l2**2) / (2 * l1 * l2)
    cos_theta2 = np.clip(cos_theta2, -1, 1)
    theta2 = np.arccos(cos_theta2)
    if not elbow_up:
        theta2 = -theta2
    
    k1 = l1 + l2 * np.cos(theta2)
    k2 = l2 * np.sin(theta2)
    theta1 = np.arctan2(wy, wx) - np.arctan2(k2, k1)
    theta3 = phi - theta1 - theta2
    
    # Convert to degrees and check limits
    angles = np.degrees([theta1, theta2, theta3])
    for i, (angle, (min_val, max_val)) in enumerate(zip(angles, JOINT_LIMITS)):
        if not min_val <= angle <= max_val:
            raise ValueError(f"Joint {i+1} angle {angle:.1f}° out of range ({min_val}° to {max_val}°)")
    
    return angles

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

def draw_arm(screen, joints, error=None):
  #Enhanced drawing with smoother joints
    screen.fill(WHITE)
    
    def to_screen(pos):
        return int(CENTER[0] + pos[0] * SCALE), int(CENTER[1] - pos[1] * SCALE)
    
    # Draw workspace boundary
    pygame.draw.circle(screen, (220, 220, 220), CENTER, int(MAX_REACH * SCALE), 1)
    
    # Draw arm segments with anti-aliased lines
    screen_positions = [to_screen(j) for j in joints]
    for i in range(len(screen_positions) - 1):
        pygame.draw.aaline(screen, ARM_COLOR, screen_positions[i], screen_positions[i+1], 5)
    
    # Draw smooth joints
    for pos in screen_positions:
        gfxdraw.aacircle(screen, pos[0], pos[1], 8, BLACK)
        gfxdraw.filled_circle(screen, pos[0], pos[1], 8, BLACK)
    
    # Error message
    if error:
        error_text = FONT.render(f"Error: {error}", True, ERROR_COLOR)
        screen.blit(error_text, (20, 20))

def draw_input_box(screen, text):
    pygame.draw.rect(screen, BOX_COLOR, (20, HEIGHT - 60, 400, 40))
    txt_surface = FONT.render("Enter x y phi: " + text, True, BLACK)
    screen.blit(txt_surface, (30, HEIGHT - 52))

def main():
    screen = pygame.display.set_mode((WIDTH, HEIGHT))
    pygame.display.set_caption("3-Joint Robot Arm")
    clock = pygame.time.Clock()
    
    arm = RobotArm()
    input_text = ""
    current_error = None
    
    running = True
    while running:
        # Update arm position if moving
        if arm.update_position():
            pass  # Animation in progress
        
        # Handle events
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.MOUSEBUTTONDOWN:
                    mouse_x, mouse_y = pygame.mouse.get_pos()
    # Convert to robot coordinates
                    world_x = (mouse_x - CENTER[0]) / SCALE
                    world_y = (CENTER[1] - mouse_y) / SCALE
                    arm.set_target(world_x, world_y, 0)  # Default phi
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_RETURN:
                    try:
                        parts = input_text.strip().split()
                        if len(parts) == 3:
                            x, y, phi = map(float, parts)
                            error = arm.set_target(x, y, phi)
                            if isinstance(error, str):
                                current_error = error
                            else:
                                current_error = None
                        else:
                            current_error = "Enter exactly 3 values (x y phi)"
                    except ValueError as e:
                        current_error = str(e)
                    input_text = ""
                elif event.key == pygame.K_BACKSPACE:
                    input_text = input_text[:-1]
                 # In your event loop:
   
                else:
                    input_text += event.unicode
                
        
        # Drawing
        draw_arm(screen, arm.get_joint_positions(), current_error)
        draw_input_box(screen, input_text)
        pygame.display.flip()
        clock.tick(60)  # Higher frame rate for smoother animation
        
    arm.live_plot_running = False
    arm.plot_thread.join()
    pygame.quit()
    sys.exit()

if __name__ == "__main__":
    main()