import torch
import random
import numpy as np
from collections import deque
from game import SnakeGameAI, Direction, Point, BLOCK_SIZE
from model import Linear_QNet, QTrainer

MAX_MEMORY = 100_000
BATCH_SIZE = 1000
LR = 0.001

class Agent:
    def __init__(self):
        self.n_games = 0
        self.epsilon = 0 # Rastgelelik oranı
        self.gamma = 0.9 # İndirim oranı (gelecek ödüllerin önemi)
        self.memory = deque(maxlen=MAX_MEMORY) 
        self.model = Linear_QNet(11, 256, 3) # 11 Girdi (Durum), 3 Çıktı (Hareket)
        self.model_loaded = self.model.load()
        self.trainer = QTrainer(self.model, lr=LR, gamma=self.gamma)

    def is_trap(self, game, point):
        return not game.is_safe_point(point)

    def get_state(self, game):
        head = game.snake[0]
        point_l = Point(head.x - BLOCK_SIZE, head.y)
        point_r = Point(head.x + BLOCK_SIZE, head.y)
        point_u = Point(head.x, head.y - BLOCK_SIZE)
        point_d = Point(head.x, head.y + BLOCK_SIZE)
        
        dir_l = game.direction == Direction.LEFT
        dir_r = game.direction == Direction.RIGHT
        dir_u = game.direction == Direction.UP
        dir_d = game.direction == Direction.DOWN

        state = [
            # Tehlike Düz
            (dir_r and self.is_trap(game, point_r)) or 
            (dir_l and self.is_trap(game, point_l)) or 
            (dir_u and self.is_trap(game, point_u)) or 
            (dir_d and self.is_trap(game, point_d)),

            # Tehlike Sağ
            (dir_u and self.is_trap(game, point_r)) or 
            (dir_d and self.is_trap(game, point_l)) or 
            (dir_l and self.is_trap(game, point_u)) or 
            (dir_r and self.is_trap(game, point_d)),

            # Tehlike Sol
            (dir_d and self.is_trap(game, point_r)) or 
            (dir_u and self.is_trap(game, point_l)) or 
            (dir_r and self.is_trap(game, point_u)) or 
            (dir_l and self.is_trap(game, point_d)),
            
            # Hareket Yönü
            dir_l,
            dir_r,
            dir_u,
            dir_d,
            
            # Yem Yeri
            game.food.x < game.head.x,  # Yem solda
            game.food.x > game.head.x,  # Yem sağda
            game.food.y < game.head.y,  # Yem yukarıda
            game.food.y > game.head.y   # Yem aşağıda
        ]

        return np.array(state, dtype=int)

    def remember(self, state, action, reward, next_state, done):
        self.memory.append((state, action, reward, next_state, done))

    def train_long_memory(self):
        if len(self.memory) > BATCH_SIZE:
            mini_sample = random.sample(self.memory, BATCH_SIZE)
        else:
            mini_sample = self.memory

        states, actions, rewards, next_states, dones = zip(*mini_sample)
        self.trainer.train_step(states, actions, rewards, next_states, dones)

    def train_short_memory(self, state, action, reward, next_state, done):
        self.trainer.train_step(state, action, reward, next_state, done)

    def get_action(self, state, game=None):
        # Epsilon-Greedy Stratejisi: Başlangıçta rastgele keşfet, zamanla modele bırak
        self.epsilon = max(0, 80 - self.n_games)
        if self.model_loaded:
            self.epsilon = 0

        # Hamilton döngüsüne göre güvenli hamleleri belirle (0: Düz, 1: Sağ, 2: Sol)
        # Kalkan (Action Masking): Yalnızca intihar/tuzak olmayan hamleler seçilebilir
        safe_moves = [0, 1, 2]
        if game is not None:
            clock_wise = [Direction.RIGHT, Direction.DOWN, Direction.LEFT, Direction.UP]
            idx = clock_wise.index(game.direction)
            directions = [
                clock_wise[idx],              # Düz
                clock_wise[(idx + 1) % 4],    # Sağ
                clock_wise[(idx - 1) % 4]     # Sol
            ]
            candidate_safe = []
            for action_idx, d in enumerate(directions):
                x, y = game.head.x, game.head.y
                if d == Direction.RIGHT: x += BLOCK_SIZE
                elif d == Direction.LEFT: x -= BLOCK_SIZE
                elif d == Direction.DOWN: y += BLOCK_SIZE
                elif d == Direction.UP: y -= BLOCK_SIZE
                pt = Point(x, y)
                if game.is_safe_point(pt):
                    candidate_safe.append(action_idx)
            if candidate_safe:
                safe_moves = candidate_safe

        final_move = [0, 0, 0]
        # 1. Keşif (Exploration): Güvenli seçenekler arasından tamamen rastgele dene
        if random.randint(0, 200) < self.epsilon:
            move = random.choice(safe_moves)
            final_move[move] = 1
        # 2. Sömürü (Exploitation): Kararı tamamen yapay sinir ağına (Q-Net) bırak
        else:
            state0 = torch.tensor(state, dtype=torch.float)
            prediction = self.model(state0)
            # Güvensiz/ölümcül hamleleri maskele (Action Masking)
            masked_pred = prediction.clone()
            for i in range(3):
                if i not in safe_moves:
                    masked_pred[i] = -float('inf')
            move = torch.argmax(masked_pred).item()
            final_move[move] = 1

        return final_move

def train(w=640, h=480):
    agent = Agent()
    game = SnakeGameAI(w=w, h=h)
    
    # En yüksek skor
    record = 0
    
    while True:
        # Eski durumu al
        state_old = agent.get_state(game)

        # Hareketi belirle (güvenlik kalkanı için game nesnesi ile)
        final_move = agent.get_action(state_old, game)

        # Hareketi uygula ve yeni durumu al
        reward, done, score = game.play_step(final_move)
        state_new = agent.get_state(game)

        # Kısa süreli hafızayı eğit (anlık öğrenme)
        agent.train_short_memory(state_old, final_move, reward, state_new, done)

        # Hatırla
        agent.remember(state_old, final_move, reward, state_new, done)

        if done:
            # Oyun bitti, uzun süreli hafızayı eğit (tecrübe tekrarı)
            game.reset()
            agent.n_games += 1
            agent.train_long_memory()

            if score > record:
                record = score
                agent.model.save()

            print('Oyun:', agent.n_games, 'Skor:', score, 'Rekor:', record)

if __name__ == '__main__':
    print("Ekran Modu Seçimi:")
    print("1. Normal Ekran (640x480)")
    print("2. iPhone Ekranı (360x780)")
    
    choice = input("Seçiminiz (1 veya 2): ")
    
    if choice == '2':
        train(360, 780)
    else:
        train()