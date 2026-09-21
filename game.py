import pygame
import random
from enum import Enum
from collections import namedtuple
import numpy as np

class Direction(Enum):
    RIGHT = 1
    LEFT = 2
    UP = 3
    DOWN = 4

Point = namedtuple('Point', 'x, y')

# Renkler
WHITE = (255, 255, 255)
RED = (200,0,0)
BLUE1 = (0, 0, 255)
BLUE2 = (0, 100, 255)
BLACK = (0,0,0)

BLOCK_SIZE = 20
SPEED = 100

def hamiltonian_cycle(width, height):
    """Her kareyi tam bir kez ziyaret eden ve başladığı yere dönen döngü."""
    if min(width, height) < 4 or (width % 2 and height % 2):
        raise ValueError("Boyutlar en az 4 olmalı ve en az bir boyut çift olmalıdır")
    if height % 2:
        return [(y, x) for x, y in hamiltonian_cycle(height, width)]
    path = [(0, 0)]
    for y in range(height):
        xs = range(1, width) if y % 2 == 0 else range(width - 1, 0, -1)
        path.extend((x, y) for x in xs)
    path.extend((0, y) for y in range(height - 1, 0, -1))
    return path

class SnakeGameAI:
    def __init__(self, w=640, h=480):
        self.w = int(w)
        self.h = int(h)
        self.grid_w = self.w // BLOCK_SIZE
        self.grid_h = self.h // BLOCK_SIZE
        self.capacity = self.grid_w * self.grid_h

        # Hamilton döngüsünü ve koordinat indekslerini oluştur
        raw_cycle = hamiltonian_cycle(self.grid_w, self.grid_h)
        self.cycle = [Point(x * BLOCK_SIZE, y * BLOCK_SIZE) for x, y in raw_cycle]
        self.cycle_indices = {pt: idx for idx, pt in enumerate(self.cycle)}
        
        # Sadece temel pygame modüllerini başlatıyoruz
        pygame.init()
            
        self.display = pygame.display.set_mode((self.w, self.h))
        pygame.display.set_caption('Yılan Oyunu - Yapay Zeka')
        self.clock = pygame.time.Clock()
        self.reset()

    def reset(self):
        # Yılanı döngü üzerinde sıralı ve güvenli başlat
        mid_pt = Point((self.grid_w // 2) * BLOCK_SIZE, (self.grid_h // 2) * BLOCK_SIZE)
        start = self.cycle_indices.get(mid_pt, 0)
        self.head = self.cycle[start]
        self.snake = [self.cycle[(start - i) % self.capacity] for i in range(3)]
        
        # Yönü döngü yönüne göre ayarla
        dx = self.head.x - self.snake[1].x
        dy = self.head.y - self.snake[1].y
        if dx > 0: self.direction = Direction.RIGHT
        elif dx < 0: self.direction = Direction.LEFT
        elif dy > 0: self.direction = Direction.DOWN
        else: self.direction = Direction.UP

        self.score = 0
        self.food = None
        self._place_food()
        self.frame_iteration = 0

    def is_safe_point(self, pt):
        """Hamilton döngüsü invariantı ile noktanın güvenli olup olmadığını doğrular."""
        # 1. Duvar veya gövde çarpışması kontrolü
        if self.is_collision(pt):
            return False
        
        if pt not in self.cycle_indices or self.head not in self.cycle_indices:
            return not self.is_collision(pt)

        head_idx = self.cycle_indices[self.head]
        target_idx = self.cycle_indices[pt]
        tail_idx = self.cycle_indices[self.snake[-1]]

        advance = (target_idx - head_idx) % self.capacity
        tail_distance = (tail_idx - head_idx) % self.capacity

        # Normal döngü adımı her zaman güvenlidir (advance == 1)
        if advance == 1:
            return True

        # Yem mesafesi: Kestirme yemi asla atlamamalıdır
        food_distance = self.capacity
        if self.food is not None and self.food in self.cycle_indices:
            food_distance = (self.cycle_indices[self.food] - head_idx) % self.capacity

        # Güvenli kestirme: kuyruğu aşmamalı VE yemi atlamamalıdır
        if advance < tail_distance and advance <= food_distance:
            return True

        return False

    def _place_food(self):
        x = random.randint(0, (self.w-BLOCK_SIZE )//BLOCK_SIZE )*BLOCK_SIZE 
        y = random.randint(0, (self.h-BLOCK_SIZE )//BLOCK_SIZE )*BLOCK_SIZE
        self.food = Point(x, y)
        if self.food in self.snake:
            self._place_food()

    def play_step(self, action):
        self.frame_iteration += 1
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
                quit()
        
        self._move(action)
        self.snake.insert(0, self.head)
        
        reward = 0
        game_over = False
        if self.is_collision() or self.frame_iteration > 100*len(self.snake):
            game_over = True
            reward = -10
            return reward, game_over, self.score

        if self.head == self.food:
            self.score += 1
            reward = 10
            self._place_food()
        else:
            self.snake.pop()
        
        self._update_ui()
        self.clock.tick(SPEED)
        
        return reward, game_over, self.score

    def is_collision(self, pt=None):
        if pt is None:
            pt = self.head
        if pt.x > self.w - BLOCK_SIZE or pt.x < 0 or pt.y > self.h - BLOCK_SIZE or pt.y < 0:
            return True
        if pt in self.snake[1:]:
            return True
        return False

    def _update_ui(self):
        self.display.fill(BLACK)
        for pt in self.snake:
            pygame.draw.rect(self.display, BLUE1, pygame.Rect(pt.x, pt.y, BLOCK_SIZE, BLOCK_SIZE))
            pygame.draw.rect(self.display, BLUE2, pygame.Rect(pt.x+4, pt.y+4, 12, 12))
            
        pygame.draw.rect(self.display, RED, pygame.Rect(self.food.x, self.food.y, BLOCK_SIZE, BLOCK_SIZE))
        
        # Font olmadan sadece başlığı güncelleyerek skoru gösterelim
        pygame.display.set_caption(f'Yılan Oyunu - Yapay Zeka | Skor: {self.score}')
        pygame.display.flip()

    def _move(self, action):
        clock_wise = [Direction.RIGHT, Direction.DOWN, Direction.LEFT, Direction.UP]
        idx = clock_wise.index(self.direction)

        if np.array_equal(action, [1, 0, 0]):
            new_dir = clock_wise[idx]
        elif np.array_equal(action, [0, 1, 0]):
            next_idx = (idx + 1) % 4
            new_dir = clock_wise[next_idx]
        else:
            next_idx = (idx - 1) % 4
            new_dir = clock_wise[next_idx]

        self.direction = new_dir

        x = self.head.x
        y = self.head.y
        if self.direction == Direction.RIGHT:
            x += BLOCK_SIZE
        elif self.direction == Direction.LEFT:
            x -= BLOCK_SIZE
        elif self.direction == Direction.DOWN:
            y += BLOCK_SIZE
        elif self.direction == Direction.UP:
            y -= BLOCK_SIZE

        self.head = Point(x, y)