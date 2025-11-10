"""
Reinforcement Learning Agent - DQN-based agent that learns from experience.
"""

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from collections import deque
import random
from typing import Dict, Any, Tuple
from .base_agent import BaseAgent


class DQN(nn.Module):
    """Deep Q-Network for NetHack."""
    
    def __init__(self, observation_shape: Tuple, n_actions: int):
        super(DQN, self).__init__()
        
        # Assuming screen observation with shape (H, W, C) or flattened
        # For simplicity, we'll use a small CNN for screen glyphs
        self.conv = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=8, stride=4),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=4, stride=2),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, stride=1),
            nn.ReLU()
        )
        
        # Calculate conv output size
        conv_out_size = self._get_conv_out_size(observation_shape)
        
        self.fc = nn.Sequential(
            nn.Linear(conv_out_size, 512),
            nn.ReLU(),
            nn.Linear(512, n_actions)
        )
    
    def _get_conv_out_size(self, shape):
        """Calculate the output size of conv layers."""
        # Assuming square input or using first two dims
        o = self.conv(torch.zeros(1, 1, shape[0], shape[1]))
        return int(np.prod(o.size()))
    
    def forward(self, x):
        """Forward pass through the network."""
        x = self.conv(x)
        x = x.view(x.size(0), -1)
        return self.fc(x)


class ReplayBuffer:
    """Experience replay buffer for stable learning."""
    
    def __init__(self, capacity: int = 10000):
        self.buffer = deque(maxlen=capacity)
    
    def push(self, state, action, reward, next_state, done):
        """Add experience to buffer."""
        self.buffer.append((state, action, reward, next_state, done))
    
    def sample(self, batch_size: int):
        """Sample a batch of experiences."""
        return random.sample(self.buffer, batch_size)
    
    def __len__(self):
        return len(self.buffer)


class RLAgent(BaseAgent):
    """
    Deep Q-Learning agent for NetHack.
    
    Uses:
    - Deep Q-Network (DQN)
    - Experience replay
    - Target network
    - Epsilon-greedy exploration
    """
    
    def __init__(self, action_space, observation_space, config=None):
        super().__init__(action_space, observation_space, config)
        
        # Configuration
        self.lr = self.config.get('learning_rate', 1e-4)
        self.gamma = self.config.get('gamma', 0.99)
        self.epsilon = self.config.get('epsilon_start', 1.0)
        self.epsilon_min = self.config.get('epsilon_min', 0.01)
        self.epsilon_decay = self.config.get('epsilon_decay', 0.995)
        self.batch_size = self.config.get('batch_size', 32)
        self.target_update = self.config.get('target_update_freq', 1000)
        self.buffer_size = self.config.get('buffer_size', 10000)
        
        # Get screen dimensions from observation space
        # NLE provides glyphs as 21x79 grid typically
        self.screen_shape = (21, 79)  # Standard NetHack terminal size
        
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Networks
        self.policy_net = DQN(self.screen_shape, action_space.n).to(self.device)
        self.target_net = DQN(self.screen_shape, action_space.n).to(self.device)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval()
        
        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=self.lr)
        self.replay_buffer = ReplayBuffer(self.buffer_size)
        
        # Statistics
        self.training = True
        self.total_reward = 0.0
        self.episode_rewards = []
        self.losses = []
        self.last_state = None
        self.last_action = None
        
    def _preprocess_observation(self, observation: Dict) -> torch.Tensor:
        """
        Convert observation to format suitable for network.
        
        Args:
            observation: NLE observation dict
            
        Returns:
            Preprocessed tensor
        """
        # Extract glyphs (the main screen representation)
        glyphs = observation.get('glyphs', observation.get('chars', None))
        
        if glyphs is None:
            # Fallback to a default screen
            glyphs = np.zeros(self.screen_shape, dtype=np.float32)
        else:
            glyphs = np.array(glyphs, dtype=np.float32)
            # Normalize glyph values
            glyphs = glyphs / 5990.0  # Max glyph value in NetHack
        
        # Add batch and channel dimensions
        glyphs = torch.from_numpy(glyphs).unsqueeze(0).unsqueeze(0).to(self.device)
        return glyphs
        
    def act(self, observation: Dict, reward: float = 0.0, done: bool = False) -> int:
        """
        Select action using epsilon-greedy policy.
        
        Args:
            observation: Current game state
            reward: Reward from previous action
            done: Whether episode is done
            
        Returns:
            Selected action
        """
        self.step_count += 1
        self.total_reward += reward
        
        # Store transition from previous step
        if self.training and self.last_state is not None:
            current_state = self._preprocess_observation(observation)
            self.replay_buffer.push(
                self.last_state, 
                self.last_action, 
                reward, 
                current_state if not done else None, 
                done
            )
            
            # Learn from experience
            if len(self.replay_buffer) >= self.batch_size:
                self._learn()
        
        if done:
            self.episode_rewards.append(self.total_reward)
            self.total_reward = 0.0
            self.last_state = None
            self.last_action = None
            return 0  # Arbitrary action since episode is done
        
        # Select action
        state = self._preprocess_observation(observation)
        
        if self.training and random.random() < self.epsilon:
            action = self.action_space.sample()
        else:
            with torch.no_grad():
                q_values = self.policy_net(state)
                action = q_values.argmax().item()
        
        # Store for next transition
        self.last_state = state
        self.last_action = action
        
        # Decay epsilon
        if self.training:
            self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)
        
        return action
    
    def _learn(self):
        """Update network using a batch from replay buffer."""
        if len(self.replay_buffer) < self.batch_size:
            return
        
        # Sample batch
        transitions = self.replay_buffer.sample(self.batch_size)
        batch = list(zip(*transitions))
        
        state_batch = torch.cat(batch[0])
        action_batch = torch.tensor(batch[1], device=self.device)
        reward_batch = torch.tensor(batch[2], device=self.device, dtype=torch.float32)
        non_final_mask = torch.tensor([s is not None for s in batch[3]], device=self.device)
        non_final_next_states = torch.cat([s for s in batch[3] if s is not None])
        
        # Compute Q(s_t, a)
        state_action_values = self.policy_net(state_batch).gather(1, action_batch.unsqueeze(1))
        
        # Compute V(s_{t+1}) for all next states
        next_state_values = torch.zeros(self.batch_size, device=self.device)
        if non_final_next_states.size(0) > 0:
            with torch.no_grad():
                next_state_values[non_final_mask] = self.target_net(non_final_next_states).max(1)[0]
        
        # Compute expected Q values
        expected_state_action_values = (next_state_values * self.gamma) + reward_batch
        
        # Compute loss
        loss = nn.SmoothL1Loss()(state_action_values, expected_state_action_values.unsqueeze(1))
        
        # Optimize
        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.policy_net.parameters(), 1.0)
        self.optimizer.step()
        
        self.losses.append(loss.item())
        
        # Update target network
        if self.step_count % self.target_update == 0:
            self.target_net.load_state_dict(self.policy_net.state_dict())
    
    def reset(self):
        """Reset for new episode."""
        super().reset()
        self.total_reward = 0.0
        self.last_state = None
        self.last_action = None
    
    def train_mode(self):
        """Set to training mode."""
        self.training = True
        self.policy_net.train()
    
    def eval_mode(self):
        """Set to evaluation mode."""
        self.training = False
        self.policy_net.eval()
    
    def save(self, path: str):
        """Save model checkpoint."""
        torch.save({
            'policy_net': self.policy_net.state_dict(),
            'target_net': self.target_net.state_dict(),
            'optimizer': self.optimizer.state_dict(),
            'epsilon': self.epsilon,
            'step_count': self.step_count,
            'episode_count': self.episode_count
        }, path)
        print(f"Model saved to {path}")
    
    def load(self, path: str):
        """Load model checkpoint."""
        checkpoint = torch.load(path, map_location=self.device)
        self.policy_net.load_state_dict(checkpoint['policy_net'])
        self.target_net.load_state_dict(checkpoint['target_net'])
        self.optimizer.load_state_dict(checkpoint['optimizer'])
        self.epsilon = checkpoint['epsilon']
        self.step_count = checkpoint['step_count']
        self.episode_count = checkpoint['episode_count']
        print(f"Model loaded from {path}")
    
    def get_stats(self) -> Dict[str, Any]:
        """Return training statistics."""
        stats = super().get_stats()
        stats.update({
            'epsilon': self.epsilon,
            'mean_reward': np.mean(self.episode_rewards[-100:]) if self.episode_rewards else 0.0,
            'mean_loss': np.mean(self.losses[-100:]) if self.losses else 0.0,
            'buffer_size': len(self.replay_buffer),
            'agent_type': 'rl_dqn'
        })
        return stats

