"""
Base Agent class that all agents should inherit from.
"""

from abc import ABC, abstractmethod
from typing import Any, Dict, Optional
import numpy as np


class BaseAgent(ABC):
    """Abstract base class for all NetHack agents."""
    
    def __init__(self, action_space, observation_space, config: Optional[Dict[str, Any]] = None):
        """
        Initialize the agent.
        
        Args:
            action_space: The gym action space
            observation_space: The gym observation space
            config: Optional configuration dictionary
        """
        self.action_space = action_space
        self.observation_space = observation_space
        self.config = config or {}
        self.episode_count = 0
        self.step_count = 0
        
    @abstractmethod
    def act(self, observation: Dict, reward: float = 0.0, done: bool = False) -> int:
        """
        Select an action based on the current observation.
        
        Args:
            observation: The current game state observation
            reward: The reward from the previous action
            done: Whether the episode is done
            
        Returns:
            action: An integer representing the action to take
        """
        pass
    
    def reset(self):
        """Reset the agent for a new episode."""
        self.episode_count += 1
        
    def save(self, path: str):
        """Save the agent's state/model to disk."""
        pass
    
    def load(self, path: str):
        """Load the agent's state/model from disk."""
        pass
    
    def train_mode(self):
        """Set the agent to training mode."""
        pass
    
    def eval_mode(self):
        """Set the agent to evaluation mode."""
        pass
    
    def get_stats(self) -> Dict[str, Any]:
        """Return statistics about the agent."""
        return {
            'episode_count': self.episode_count,
            'step_count': self.step_count
        }

