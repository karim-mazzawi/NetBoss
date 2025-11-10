"""
Random Agent - Baseline agent that takes random actions.
"""

import numpy as np
from typing import Dict, Any
from .base_agent import BaseAgent


class RandomAgent(BaseAgent):
    """
    A simple baseline agent that selects actions uniformly at random.
    
    This agent is useful for:
    - Establishing a baseline performance metric
    - Testing the environment setup
    - Understanding the action space and game mechanics
    """
    
    def __init__(self, action_space, observation_space, config=None):
        super().__init__(action_space, observation_space, config)
        self.total_reward = 0.0
        self.episode_rewards = []
        
    def act(self, observation: Dict, reward: float = 0.0, done: bool = False) -> int:
        """
        Select a random action from the action space.
        
        Args:
            observation: Current game state (unused for random agent)
            reward: Reward from previous action
            done: Whether episode is complete
            
        Returns:
            A random action integer
        """
        self.step_count += 1
        self.total_reward += reward
        
        if done:
            self.episode_rewards.append(self.total_reward)
            self.total_reward = 0.0
        
        return self.action_space.sample()
    
    def reset(self):
        """Reset for a new episode."""
        super().reset()
        self.total_reward = 0.0
    
    def get_stats(self) -> Dict[str, Any]:
        """Return agent statistics."""
        stats = super().get_stats()
        stats.update({
            'mean_reward': np.mean(self.episode_rewards) if self.episode_rewards else 0.0,
            'total_episodes': len(self.episode_rewards),
            'agent_type': 'random'
        })
        return stats

