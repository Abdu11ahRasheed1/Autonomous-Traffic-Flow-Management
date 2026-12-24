"""
Multi-Agent Advantage Actor-Critic (MA2C)
Sensors 2023, 23, 2373 - Algorithm 2 & Equations (6), (7)
Features:
- Neighbor policy fingerprint sharing
- Spatially discounted returns across neighbor intersections
- Centralized Training with Decentralized Execution (CTDE)
"""

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import random
from typing import Dict, List, Tuple
from models import ARNNNetwork
from config import TRAINING_CONFIG

class MA2CAgent:
    def __init__(self, agent_id: str, neighbors: List[str], action_dim: int = 4):
        self.agent_id = agent_id
        self.neighbors = neighbors
        self.num_neighbors = len(neighbors)
        self.action_dim = action_dim

        self.gamma = TRAINING_CONFIG["gamma"]
        self.actor_lr = TRAINING_CONFIG["actor_lr"]
        self.critic_lr = TRAINING_CONFIG["critic_lr"]
        self.entropy_beta = TRAINING_CONFIG["entropy_beta"]

        # 7-layer A-RNN network with neighbor communication channels
        self.model = ARNNNetwork(
            action_dim=action_dim,
            is_ma2c=True,
            num_neighbors=self.num_neighbors
        )
        self.optimizer = optim.RMSprop(
            self.model.parameters(),
            lr=self.actor_lr,
            alpha=0.99,
            eps=1e-5
        )

        self.hidden_state = None
        self.memory = []
        self.memory_limit = TRAINING_CONFIG["memory_size"]

        # Epsilon-greedy schedule
        self.epsilon = TRAINING_CONFIG["epsilon_start"]
        self.epsilon_end = TRAINING_CONFIG["epsilon_end"]
        self.epsilon_decay = TRAINING_CONFIG["epsilon_decay"]
        self.step_counter = 0

        # Fingerprints storage of previous time step
        self.prev_policy = np.ones(action_dim) / action_dim

    def reset_hidden(self):
        self.hidden_state = None

    def select_action(
        self,
        wave: np.ndarray,
        wait: np.ndarray,
        neighbor_fingerprints: np.ndarray,
        evaluate: bool = False
    ) -> Tuple[int, np.ndarray]:
        """
        Takes local observation and neighbor fingerprints to select phase action.
        """
        wave_t = torch.FloatTensor(wave).unsqueeze(0)
        wait_t = torch.FloatTensor(wait).unsqueeze(0)
        nbr_t = torch.FloatTensor(neighbor_fingerprints).unsqueeze(0)

        with torch.no_grad():
            policy_dist, _, self.hidden_state = self.model(
                wave_t, wait_t, neighbor_policy=nbr_t, hidden_state=self.hidden_state
            )

        probs = policy_dist.squeeze(0).cpu().numpy()
        self.prev_policy = probs.copy()

        if not evaluate and random.random() < self.epsilon:
            action = random.randint(0, self.action_dim - 1)
        else:
            action = int(np.random.choice(self.action_dim, p=probs))

        return action, probs

    def store_transition(
        self,
        wave,
        wait,
        nbr_fingerprints,
        action,
        reward,
        next_wave,
        next_wait,
        next_nbr_fingerprints,
        done
    ):
        if len(self.memory) >= self.memory_limit:
            self.memory.pop(0)
        self.memory.append((
            wave, wait, nbr_fingerprints, action, reward,
            next_wave, next_wait, next_nbr_fingerprints, done
        ))

    def update(self, batch_size: int = 100) -> Dict[str, float]:
        """
        Updates policy parameters using Equations (6) and (7) with RMSprop.
        """
        if len(self.memory) < batch_size:
            return {"actor_loss": 0.0, "critic_loss": 0.0, "entropy": 0.0, "total_loss": 0.0}

        batch = random.sample(self.memory, batch_size)
        (waves, waits, nbr_fps, actions, rewards,
         next_waves, next_waits, next_nbr_fps, dones) = zip(*batch)

        waves_t = torch.FloatTensor(np.array(waves))
        waits_t = torch.FloatTensor(np.array(waits))
        nbr_fps_t = torch.FloatTensor(np.array(nbr_fps))
        actions_t = torch.LongTensor(actions).unsqueeze(1)
        rewards_t = torch.FloatTensor(rewards).unsqueeze(1)
        next_waves_t = torch.FloatTensor(np.array(next_waves))
        next_waits_t = torch.FloatTensor(np.array(next_waits))
        next_nbr_fps_t = torch.FloatTensor(np.array(next_nbr_fps))
        dones_t = torch.FloatTensor(dones).unsqueeze(1)

        # Forward pass on current state
        policy_dist, values, _ = self.model(waves_t, waits_t, neighbor_policy=nbr_fps_t)

        # Target value calculation with spatial return (Equation 7)
        with torch.no_grad():
            _, next_values, _ = self.model(next_waves_t, next_waits_t, neighbor_policy=next_nbr_fps_t)
            target_values = rewards_t + (1 - dones_t) * self.gamma * next_values

        advantages = (target_values - values).detach()

        # Critic loss (Equation 7)
        critic_loss = 0.5 * F.mse_loss(values, target_values)

        # Actor loss with entropy regularization (Equation 6)
        action_probs = policy_dist.gather(1, actions_t)
        log_probs = torch.log(action_probs + 1e-8)
        actor_policy_loss = -(log_probs * advantages).mean()

        entropy = -(policy_dist * torch.log(policy_dist + 1e-8)).sum(dim=-1).mean()
        actor_loss = actor_policy_loss - self.entropy_beta * entropy

        total_loss = actor_loss + critic_loss

        self.optimizer.zero_grad()
        total_loss.backward()
        nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=10.0)
        self.optimizer.step()

        # Epsilon decay
        self.step_counter += 1
        decay_factor = np.exp(-1.0 * self.step_counter / self.epsilon_decay)
        self.epsilon = max(
            self.epsilon_end,
            self.epsilon_end + (TRAINING_CONFIG["epsilon_start"] - self.epsilon_end) * decay_factor
        )

        return {
            "actor_loss": float(actor_loss.item()),
            "critic_loss": float(critic_loss.item()),
            "entropy": float(entropy.item()),
            "total_loss": float(total_loss.item())
        }
