"""
Environment utilities - Wrappers and helpers for NLE environment.
"""

import gym
import nle
from typing import Optional


def make_nethack_env(
    render_mode: Optional[str] = None,
    save_ttyrec: bool = False,
    savedir: Optional[str] = None,
    character: str = "@",
    max_episode_steps: int = 5000
):
    """
    Create a NetHack Learning Environment.
    
    Args:
        render_mode: How to render ('human', 'ansi', or None)
        save_ttyrec: Whether to save ttyrec replay files
        savedir: Directory to save replays
        character: Character to play as (@ = random)
        max_episode_steps: Maximum steps per episode
        
    Returns:
        env: Configured NLE environment
    """
    try:
        # Create base environment
        env = gym.make(
            "NetHackScore-v0",  # Standard scoring task
            observation_keys=(
                "glyphs",        # Visual representation
                "chars",         # Character representation  
                "colors",        # Color information
                "specials",      # Special symbols
                "blstats",       # Bottom line stats (HP, hunger, etc.)
                "message",       # Last message
            ),
            max_episode_steps=max_episode_steps,
            savedir=savedir if save_ttyrec else None,
        )
        
        print("NetHack environment created successfully")
        print(f"Observation space: {env.observation_space.keys()}")
        print(f"Action space: {env.action_space} (n={env.action_space.n})")
        
        return env
        
    except Exception as e:
        print(f"Error creating NetHack environment: {e}")
        print("Make sure NLE is installed: pip install nle")
        raise


class ObservationWrapper(gym.ObservationWrapper):
    """
    Wrapper to preprocess observations.
    Can be extended to add additional preprocessing.
    """
    
    def __init__(self, env):
        super().__init__(env)
    
    def observation(self, obs):
        """Process observation."""
        # Add any preprocessing here
        return obs


class RewardWrapper(gym.RewardWrapper):
    """
    Wrapper to shape rewards for better learning.
    """
    
    def __init__(self, env, reward_scale: float = 0.01):
        super().__init__(env)
        self.reward_scale = reward_scale
    
    def reward(self, reward):
        """Shape reward."""
        # Scale rewards to prevent large values
        return reward * self.reward_scale


def wrap_env(env, reward_shaping: bool = False):
    """
    Apply wrappers to environment.
    
    Args:
        env: Base environment
        reward_shaping: Whether to apply reward shaping
        
    Returns:
        Wrapped environment
    """
    if reward_shaping:
        env = RewardWrapper(env)
    
    return env

