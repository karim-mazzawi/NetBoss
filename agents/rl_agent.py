"""
Deep Q-Network (DQN) Agent for NetHack.
Learns to play through reinforcement learning.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import numpy as np
from typing import Any, Dict, Optional
from collections import deque
import random

from agents.base_agent import BaseAgent


class DQN(nn.Module):
    """
    Deep Q-Network architecture.
    Takes flattened game state and outputs Q-values for each action.
    """
    
    def __init__(self, input_size: int, output_size: int, hidden_sizes: list = [512, 512]):
        """
        Initialize the DQN.
        
        Args:
            input_size: Size of flattened input
            output_size: Number of actions
            hidden_sizes: List of hidden layer sizes
        """
        super(DQN, self).__init__()
        
        layers = []
        prev_size = input_size
        
        for hidden_size in hidden_sizes:
            layers.append(nn.Linear(prev_size, hidden_size))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(0.1))
            prev_size = hidden_size
            
        layers.append(nn.Linear(prev_size, output_size))
        
        self.network = nn.Sequential(*layers)
        
    def forward(self, x):
        """Forward pass through the network."""
        return self.network(x)


class ReplayBuffer:
    """
    Experience replay buffer for training DQN.
    """
    
    def __init__(self, capacity: int = 100000):
        """
        Initialize replay buffer.
        
        Args:
            capacity: Maximum number of experiences to store
        """
        self.buffer = deque(maxlen=capacity)
        
    def push(self, state, action, reward, next_state, done):
        """Add an experience to the buffer."""
        self.buffer.append((state, action, reward, next_state, done))
        
    def sample(self, batch_size: int):
        """Sample a batch of experiences."""
        batch = random.sample(self.buffer, batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)
        return (
            np.array(states),
            np.array(actions),
            np.array(rewards),
            np.array(next_states),
            np.array(dones)
        )
        
    def __len__(self):
        """Return current buffer size."""
        return len(self.buffer)


class DQNAgent(BaseAgent):
    """
    Deep Q-Network agent that learns through experience replay.
    """
    
    def __init__(
        self, 
        action_space: int, 
        observation_space: Any,
        learning_rate: float = 0.0001,
        gamma: float = 0.99,
        epsilon_start: float = 1.0,
        epsilon_end: float = 0.01,
        epsilon_decay: float = 0.995,
        batch_size: int = 64,
        buffer_size: int = 100000,
        target_update: int = 1000,
        device: str = None
    ):
        """
        Initialize the DQN agent.
        
        Args:
            action_space: Number of possible actions
            observation_space: Observation space from environment
            learning_rate: Learning rate for optimizer
            gamma: Discount factor
            epsilon_start: Starting exploration rate
            epsilon_end: Minimum exploration rate
            epsilon_decay: Epsilon decay rate
            batch_size: Batch size for training
            buffer_size: Size of replay buffer
            target_update: Steps between target network updates
            device: Device to use (cuda/cpu)
        """
        super().__init__(action_space, observation_space)
        
        # Set device
        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)
            
        # Extract observation size (glyphs are the main observation)
        # NLE glyphs are 21x79, we'll flatten them
        self.obs_height = 21
        self.obs_width = 79
        self.input_size = self.obs_height * self.obs_width
        
        # Initialize networks
        self.policy_net = DQN(self.input_size, action_space).to(self.device)
        self.target_net = DQN(self.input_size, action_space).to(self.device)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval()
        
        # Optimizer and replay buffer
        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=learning_rate)
        self.replay_buffer = ReplayBuffer(buffer_size)
        
        # Hyperparameters
        self.gamma = gamma
        self.epsilon = epsilon_start
        self.epsilon_end = epsilon_end
        self.epsilon_decay = epsilon_decay
        self.batch_size = batch_size
        self.target_update = target_update
        
        # Training stats
        self.training_steps = 0
        self.losses = []
        
    def _process_observation(self, observation: Dict[str, Any]) -> np.ndarray:
        """
        Process observation into a format suitable for the network.
        
        Args:
            observation: Raw observation from environment
            
        Returns:
            Flattened and normalized observation
        """
        # Extract glyphs (the main game screen)
        glyphs = observation.get('glyphs', np.zeros((self.obs_height, self.obs_width)))
        
        # Flatten and normalize
        flat_obs = glyphs.flatten().astype(np.float32) / 256.0
        
        return flat_obs
        
    def act(self, observation: Dict[str, Any]) -> int:
        """
        Select an action using epsilon-greedy policy.
        
        Args:
            observation: Current game state
            
        Returns:
            Action index
        """
        # Epsilon-greedy exploration
        if random.random() < self.epsilon:
            return random.randint(0, self.action_space - 1)
            
        # Exploit: select best action according to Q-network
        state = self._process_observation(observation)
        state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
        
        with torch.no_grad():
            q_values = self.policy_net(state_tensor)
            
        return q_values.argmax().item()
        
    def update(
        self, 
        observation: Dict[str, Any], 
        action: int, 
        reward: float, 
        next_observation: Dict[str, Any], 
        done: bool, 
        info: Dict[str, Any]
    ) -> Optional[Dict[str, float]]:
        """
        Update the agent with a new experience.
        
        Args:
            observation: Current observation
            action: Action taken
            reward: Reward received
            next_observation: Next observation
            done: Whether episode ended
            info: Additional info
            
        Returns:
            Dictionary with training metrics
        """
        super().update(observation, action, reward, next_observation, done, info)
        
        # Process observations
        state = self._process_observation(observation)
        next_state = self._process_observation(next_observation)
        
        # Store experience in replay buffer
        self.replay_buffer.push(state, action, reward, next_state, done)
        
        # Train if we have enough samples
        metrics = None
        if len(self.replay_buffer) >= self.batch_size:
            metrics = self._train_step()
            
        # Update target network periodically
        if self.training_steps % self.target_update == 0:
            self.target_net.load_state_dict(self.policy_net.state_dict())
            
        return metrics
        
    def _train_step(self) -> Dict[str, float]:
        """
        Perform one training step.
        
        Returns:
            Dictionary with training metrics
        """
        # Sample batch
        states, actions, rewards, next_states, dones = self.replay_buffer.sample(self.batch_size)
        
        # Convert to tensors
        states = torch.FloatTensor(states).to(self.device)
        actions = torch.LongTensor(actions).to(self.device)
        rewards = torch.FloatTensor(rewards).to(self.device)
        next_states = torch.FloatTensor(next_states).to(self.device)
        dones = torch.FloatTensor(dones).to(self.device)
        
        # Compute Q(s, a)
        q_values = self.policy_net(states)
        q_values = q_values.gather(1, actions.unsqueeze(1)).squeeze(1)
        
        # Compute target Q values
        with torch.no_grad():
            next_q_values = self.target_net(next_states).max(1)[0]
            target_q_values = rewards + (1 - dones) * self.gamma * next_q_values
            
        # Compute loss
        loss = F.smooth_l1_loss(q_values, target_q_values)
        
        # Optimize
        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.policy_net.parameters(), 10)
        self.optimizer.step()
        
        # Update stats
        self.training_steps += 1
        self.losses.append(loss.item())
        
        # Decay epsilon
        self.epsilon = max(self.epsilon_end, self.epsilon * self.epsilon_decay)
        
        return {
            'loss': loss.item(),
            'epsilon': self.epsilon,
            'q_mean': q_values.mean().item()
        }
        
    def reset(self):
        """Reset at the start of a new episode."""
        super().reset()
        
    def save(self, path: str):
        """
        Save agent state to disk.
        
        Args:
            path: Path to save the agent
        """
        torch.save({
            'policy_net_state_dict': self.policy_net.state_dict(),
            'target_net_state_dict': self.target_net.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'epsilon': self.epsilon,
            'episode_count': self.episode_count,
            'total_steps': self.total_steps,
            'training_steps': self.training_steps,
        }, path)
        print(f"Agent saved to {path}")
        
    def load(self, path: str):
        """
        Load agent state from disk.
        
        Args:
            path: Path to load the agent from
        """
        checkpoint = torch.load(path, map_location=self.device)
        self.policy_net.load_state_dict(checkpoint['policy_net_state_dict'])
        self.target_net.load_state_dict(checkpoint['target_net_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.epsilon = checkpoint['epsilon']
        self.episode_count = checkpoint['episode_count']
        self.total_steps = checkpoint['total_steps']
        self.training_steps = checkpoint['training_steps']
        print(f"Agent loaded from {path}")
        
    def get_stats(self) -> Dict[str, Any]:
        """
        Get agent statistics.
        
        Returns:
            Dictionary of statistics
        """
        stats = super().get_stats()
        stats.update({
            'epsilon': self.epsilon,
            'buffer_size': len(self.replay_buffer),
            'training_steps': self.training_steps,
            'avg_loss': np.mean(self.losses[-100:]) if self.losses else 0.0,
        })
        return stats
        
    def __repr__(self):
        return f"DQNAgent(epsilon={self.epsilon:.3f}, buffer={len(self.replay_buffer)})"
