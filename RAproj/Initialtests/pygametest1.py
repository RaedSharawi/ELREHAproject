# -*- coding: utf-8 -*-
"""
Created on Mon Jun 23 14:56:04 2025

@author: PC410-User
"""

import pygame
pygame.init()

screen = pygame.display.set_mode((400, 400))
pygame.display.set_caption("Test Window")

running = True
while running:
    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            running = False
    screen.fill((255, 255, 255))
    pygame.draw.circle(screen, (0, 128, 255), (200, 200), 50)
    pygame.display.flip()

pygame.quit()
       