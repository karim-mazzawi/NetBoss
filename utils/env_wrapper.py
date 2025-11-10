"""
Environment wrappers and utilities for NetHack.
"""

import gym
import numpy as np
from typing import Dict, Any


def make_nethack_env(
    character: str = "mon-hum-neu-mal",
    max_episode_steps: int = 10000,
    observation_keys: tuple = ("glyphs", "blstats", "message")
):
    """
    Create a NetHack environment with sensible defaults.
    
    Args:
        character: Character role-race-alignment-gender
                  Default: monk-human-neutral-male
                  Other examples:
                  - "val-hum-neu-fem" (Valkyrie)
                  - "wiz-elf-cha-mal" (Wizard)
                  - "ran-hum-neu-fem" (Ranger)
        max_episode_steps: Maximum steps per episode
        observation_keys: Which observations to include
        
    Returns:
        NetHack gym environment
    """
    try:
        import nle
        from nle import nethack
    except ImportError:
        raise ImportError(
            "NLE (NetHack Learning Environment) is not installed. "
            "Install with: pip install nle"
        )
    
    # Create environment
    env = gym.make(
        "NetHackScore-v0",
        character=character,
        max_episode_steps=max_episode_steps,
        observation_keys=observation_keys,
    )
    
    return env


class ObservationWrapper(gym.ObservationWrapper):
    """
    Wrapper to process NetHack observations.
    Simplifies the observation space for easier processing.
    """
    
    def __init__(self, env):
        super(ObservationWrapper, self).__init__(env)
        
    def observation(self, obs: Dict[str, Any]) -> Dict[str, Any]:
        """
        Process raw observation.
        
        Args:
            obs: Raw observation from NetHack
            
        Returns:
            Processed observation
        """
        # Make a copy
        processed = obs.copy()
        
        # Ensure glyphs are in correct format
        if 'glyphs' in processed:
            glyphs = processed['glyphs']
            if not isinstance(glyphs, np.ndarray):
                processed['glyphs'] = np.array(glyphs)
        
        # Ensure blstats are accessible
        if 'blstats' in processed:
            blstats = processed['blstats']
            if not isinstance(blstats, np.ndarray):
                processed['blstats'] = np.array(blstats)
                
        # Decode message if it's bytes
        if 'message' in processed:
            msg = processed['message']
            if isinstance(msg, np.ndarray):
                processed['message_text'] = bytes(msg).decode('ascii', errors='ignore').strip()
        
        return processed


class RewardShapingWrapper(gym.RewardWrapper):
    """
    Wrapper to shape rewards for better learning.
    NetHack's default rewards are very sparse.
    """
    
    def __init__(self, env):
        super(RewardShapingWrapper, self).__init__(env)
        self.last_score = 0
        self.last_depth = 1
        self.last_gold = 0
        
    def reset(self, **kwargs):
        """Reset wrapper state."""
        obs = self.env.reset(**kwargs)
        self.last_score = 0
        self.last_depth = 1
        self.last_gold = 0
        return obs
        
    def reward(self, reward: float) -> float:
        """
        Shape the reward to provide more frequent feedback.
        
        Args:
            reward: Original reward from environment
            
        Returns:
            Shaped reward
        """
        shaped_reward = reward
        
        # Get current observation
        obs = self.env.unwrapped.last_observation
        
        if obs is not None and 'blstats' in obs:
            blstats = obs['blstats']
            
            # Reward for gaining gold
            current_gold = blstats[13] if len(blstats) > 13 else 0
            if current_gold > self.last_gold:
                shaped_reward += (current_gold - self.last_gold) * 0.01
            self.last_gold = current_gold
            
            # Reward for descending deeper
            current_depth = blstats[12] if len(blstats) > 12 else 1
            if current_depth > self.last_depth:
                shaped_reward += 10.0 * (current_depth - self.last_depth)
            self.last_depth = current_depth
            
            # Small penalty for each step to encourage efficiency
            shaped_reward -= 0.001
        
        return shaped_reward

