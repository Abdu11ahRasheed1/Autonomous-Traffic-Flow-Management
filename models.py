"""
Artificial Recurrent Neural Network (A-RNN) Architecture
Sensors 2023, 23, 2373 - Section 4.6 & Table 2
7 Layers:
- Input layer (wave, wait, neighbor policies)
- Fully Connected processing layers (FC wave: 128, FC wait: 32, FC neighbor: 64)
- 2 Convolutional Layers (Spatiotemporal feature extraction)
- 2 LSTM Layers (hidden size 64)
- Actor Head (hidden 32, ReLU -> Softmax action distribution)
- Critic Head (hidden 32, ReLU -> State-value scalar)
Optimizer: RMSprop (lr=0.01), Loss: MSE / Actor Advantage
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from typing import Tuple, Optional
from config import TRAINING_CONFIG

class ARNNNetwork(nn.Module):
    def __init__(self, action_dim: int = 4, is_ma2c: bool = False, num_neighbors: int = 3):
        super(ARNNNetwork, self).__init__()
        self.is_ma2c = is_ma2c
        self.action_dim = action_dim

        # Input preprocessing layers (Section 4.6)
        # wave features: queue / incoming vehicle count per lane (4 incoming lanes)
        self.fc_wave = nn.Linear(4, TRAINING_CONFIG["fc_wave"])   # 128 neurons
        # wait features: average waiting time per lane
        self.fc_wait = nn.Linear(4, TRAINING_CONFIG["fc_wait"])   # 32 neurons

        total_fc_dim = TRAINING_CONFIG["fc_wave"] + TRAINING_CONFIG["fc_wait"]

        # Neighbor policy fingerprint projection for MA2C (Equation 6 & Section 4.6)
        if is_ma2c:
            neighbor_input_dim = num_neighbors * action_dim
            self.fc_neighbor = nn.Linear(neighbor_input_dim, TRAINING_CONFIG["fc_neighbor"]) # 64 neurons
            total_fc_dim += TRAINING_CONFIG["fc_neighbor"]
        else:
            self.fc_neighbor = None

        # 2 Convolutional Layers for Spatiotemporal aggregation across incoming lane channels
        # Reshape [batch, total_fc_dim] -> [batch, 1, total_fc_dim]
        self.conv1 = nn.Conv1d(in_channels=1, out_channels=16, kernel_size=3, padding=1)
        self.conv2 = nn.Conv1d(in_channels=16, out_channels=32, kernel_size=3, padding=1)

        conv_out_dim = 32 * total_fc_dim

        # Project down to LSTM input
        self.proj_lstm = nn.Linear(conv_out_dim, TRAINING_CONFIG["lstm_hidden"])

        # 2 LSTM Layers (hidden_size 64)
        self.lstm = nn.LSTM(
            input_size=TRAINING_CONFIG["lstm_hidden"],
            hidden_size=TRAINING_CONFIG["lstm_hidden"],
            num_layers=2,
            batch_first=True
        )

        # Actor head (hidden 32 -> action distribution)
        self.actor_fc = nn.Linear(TRAINING_CONFIG["lstm_hidden"], TRAINING_CONFIG["actor_hidden"])
        self.actor_out = nn.Linear(TRAINING_CONFIG["actor_hidden"], action_dim)

        # Critic head (hidden 32 -> state-value scalar)
        self.critic_fc = nn.Linear(TRAINING_CONFIG["lstm_hidden"], TRAINING_CONFIG["critic_hidden"])
        self.critic_out = nn.Linear(TRAINING_CONFIG["critic_hidden"], 1)

    def forward(
        self,
        wave: torch.Tensor,
        wait: torch.Tensor,
        neighbor_policy: Optional[torch.Tensor] = None,
        hidden_state: Optional[Tuple[torch.Tensor, torch.Tensor]] = None
    ) -> Tuple[torch.Tensor, torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        """
        Forward pass.
        Returns:
            policy_dist: torch.Tensor [batch, action_dim] (Softmax action probabilities)
            value: torch.Tensor [batch, 1] (Critic state-value prediction)
            next_hidden_state: (h_n, c_n) LSTM hidden states
        """
        h_wave = F.relu(self.fc_wave(wave))
        h_wait = F.relu(self.fc_wait(wait))

        if self.is_ma2c and self.fc_neighbor is not None and neighbor_policy is not None:
            h_neighbor = F.relu(self.fc_neighbor(neighbor_policy))
            combined = torch.cat([h_wave, h_wait, h_neighbor], dim=-1)
        else:
            combined = torch.cat([h_wave, h_wait], dim=-1)

        # 2 Conv layers
        # Shape: [batch, 1, total_dim]
        conv_in = combined.unsqueeze(1)
        c1 = F.relu(self.conv1(conv_in))
        c2 = F.relu(self.conv2(c1))

        # Flatten conv features
        b_size = c2.size(0)
        c2_flat = c2.view(b_size, -1)
        lstm_in = F.relu(self.proj_lstm(c2_flat)).unsqueeze(1)  # [batch, 1, 64]

        # 2 LSTM layers
        lstm_out, next_hidden = self.lstm(lstm_in, hidden_state)
        lstm_feat = lstm_out[:, -1, :]  # [batch, 64]

        # Actor head (ReLU activation as specified in Section 4.6)
        act_h = F.relu(self.actor_fc(lstm_feat))
        policy_logits = self.actor_out(act_h)
        policy_dist = F.softmax(policy_logits, dim=-1)

        # Critic head
        crit_h = F.relu(self.critic_fc(lstm_feat))
        value = self.critic_out(crit_h)

        return policy_dist, value, next_hidden
