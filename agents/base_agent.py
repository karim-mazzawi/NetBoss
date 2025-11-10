"""
Base Agent class that all NetHack agents should inherit from.
"""

from abc import ABC, abstractmethod
from typing import Any, Dict, Optional


class BaseAgent(ABC):
    """
    Abstract base class for NetHack agents.
    
    All agents should inherit from this class and implement the act() method.
    """
    
    def __init__(self, action_space: int, observation_space: Any):
        """
        Initialize the agent.
        
        Args:
            action_space: Number of possible actions
            observation_space: Observation space from the environment
        """
        self.action_space = action_space
        self.observation_space = observation_space
        self.episode_count = 0
        self.total_steps = 0
        
    @abstractmethod
    def act(self, observation: Dict[str, Any]) -> int:
        """
        Select an action based on the current observation.
        
        Args:
            observation: Dictionary containing game state information
            
        Returns:
            Action index to take
        """
        pass
    
    def reset(self):
        """
        Reset the agent at the start of a new episode.
        Called automatically at episode start.
        """
        self.episode_count += 1
        
    def update(self, observation: Dict[str, Any], action: int, 
               reward: float, next_observation: Dict[str, Any], 
               done: bool, info: Dict[str, Any]) -> Optional[Dict[str, float]]:
        """
        Update the agent with experience (for learning agents).
        
        Args:
            observation: Current observation
            action: Action taken
            reward: Reward received
            next_observation: Next observation
            done: Whether episode ended
            info: Additional info from environment
            
        Returns:
            Optional dictionary of metrics (loss, etc.)
        """
        self.total_steps += 1
        return None
    
    def save(self, path: str):
        """
        Save agent state to disk.
        
        Args:
            path: Path to save the agent
        """
        pass
    
    def load(self, path: str):
        """
        Load agent state from disk.
        
        Args:
            path: Path to load the agent from
        """
        pass
    
    def get_stats(self) -> Dict[str, Any]:
        """
        Get agent statistics.
        
        Returns:
            Dictionary of statistics
        """
        return {
            'episode_count': self.episode_count,
            'total_steps': self.total_steps,
        }
