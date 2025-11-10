"""
Random Agent - Takes random actions.
Useful as a baseline to compare other agents against.
"""

import numpy as np
from typing import Any, Dict
from agents.base_agent import BaseAgent


class RandomAgent(BaseAgent):
    """
    Agent that selects actions uniformly at random.
    
    This serves as a baseline to evaluate more sophisticated agents.
    """
    
    def __init__(self, action_space: int, observation_space: Any, seed: int = None):
        """
        Initialize the random agent.
        
        Args:
            action_space: Number of possible actions
            observation_space: Observation space from the environment
            seed: Random seed for reproducibility
        """
        super().__init__(action_space, observation_space)
        self.rng = np.random.RandomState(seed)
        
    def act(self, observation: Dict[str, Any]) -> int:
        """
        Select a random action.
        
        Args:
            observation: Current game state (not used)
            
        Returns:
            Random action index
        """
        return self.rng.randint(0, self.action_space)
    
    def reset(self):
        """Reset episode counter."""
        super().reset()
        
    def __repr__(self):
        return f"RandomAgent(action_space={self.action_space})"
