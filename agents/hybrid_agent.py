"""
Hybrid Agent for NetHack.
Combines rule-based logic with learned behaviors for robust gameplay.
"""

import numpy as np
import torch
import torch.nn as nn
from typing import Any, Dict, Optional

from agents.base_agent import BaseAgent


class SimplePolicy(nn.Module):
    """Simple neural network for decision making in uncertain situations."""
    
    def __init__(self, input_size: int, output_size: int):
        super(SimplePolicy, self).__init__()
        self.network = nn.Sequential(
            nn.Linear(input_size, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, output_size),
            nn.Softmax(dim=-1)
        )
        
    def forward(self, x):
        return self.network(x)


class HybridAgent(BaseAgent):
    """
    Hybrid agent that combines:
    1. Hand-crafted rules for common scenarios (exploration, combat, survival)
    2. Neural network for complex decision-making
    
    This approach leverages domain knowledge while maintaining flexibility.
    """
    
    def __init__(
        self, 
        action_space: int, 
        observation_space: Any,
        rule_confidence_threshold: float = 0.7,
        device: str = None
    ):
        """
        Initialize the hybrid agent.
        
        Args:
            action_space: Number of possible actions
            observation_space: Observation space from environment
            rule_confidence_threshold: Confidence threshold to use rules vs network
            device: Device to use (cuda/cpu)
        """
        super().__init__(action_space, observation_space)
        
        # Set device
        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)
        
        # Neural network for uncertain situations
        self.obs_height = 21
        self.obs_width = 79
        self.input_size = self.obs_height * self.obs_width
        self.policy_net = SimplePolicy(self.input_size, action_space).to(self.device)
        
        self.rule_confidence_threshold = rule_confidence_threshold
        
        # Statistics
        self.rule_decisions = 0
        self.network_decisions = 0
        self.last_hp = 100
        
    def _process_observation(self, observation: Dict[str, Any]) -> np.ndarray:
        """Process observation into neural network input."""
        glyphs = observation.get('glyphs', np.zeros((self.obs_height, self.obs_width)))
        return glyphs.flatten().astype(np.float32) / 256.0
    
    def _get_stats(self, observation: Dict[str, Any]) -> Dict[str, Any]:
        """Extract useful statistics from observation."""
        stats = {}
        
        if 'blstats' in observation:
            blstats = observation['blstats']
            stats['hp'] = blstats[10] if len(blstats) > 10 else 100
            stats['max_hp'] = blstats[11] if len(blstats) > 11 else 100
            stats['depth'] = blstats[12] if len(blstats) > 12 else 1
            stats['gold'] = blstats[13] if len(blstats) > 13 else 0
            stats['experience'] = blstats[18] if len(blstats) > 18 else 1
            stats['hunger'] = blstats[21] if len(blstats) > 21 else 0
        else:
            stats = {'hp': 100, 'max_hp': 100, 'depth': 1, 'gold': 0, 'experience': 1, 'hunger': 0}
            
        return stats
    
    def _check_danger(self, observation: Dict[str, Any], stats: Dict[str, Any]) -> bool:
        """Check if we're in a dangerous situation."""
        # Low HP is dangerous
        hp_ratio = stats['hp'] / max(1, stats['max_hp'])
        if hp_ratio < 0.3:
            return True
            
        # Check for nearby monsters
        if 'glyphs' in observation:
            glyphs = observation['glyphs']
            center_y, center_x = glyphs.shape[0] // 2, glyphs.shape[1] // 2
            nearby = glyphs[max(0, center_y-2):center_y+3, max(0, center_x-2):center_x+3]
            
            # Monster glyphs are typically in range 381-650
            if np.any((nearby >= 381) & (nearby < 650)):
                return True
                
        return False
    
    def _find_nearby_items(self, observation: Dict[str, Any]) -> Optional[tuple]:
        """Find items near the player."""
        if 'glyphs' not in observation:
            return None
            
        glyphs = observation['glyphs']
        center_y, center_x = glyphs.shape[0] // 2, glyphs.shape[1] // 2
        
        # Search nearby area for items (glyphs > 4000 are typically items)
        for dy in range(-2, 3):
            for dx in range(-2, 3):
                y, x = center_y + dy, center_x + dx
                if 0 <= y < glyphs.shape[0] and 0 <= x < glyphs.shape[1]:
                    if glyphs[y, x] > 4000:
                        return (dy, dx)
        return None
    
    def _rule_based_action(self, observation: Dict[str, Any], stats: Dict[str, Any]) -> Optional[tuple]:
        """
        Apply rule-based logic to select an action.
        
        Returns:
            (action, confidence) if rule applies, None otherwise
        """
        # Rule 1: If HP very low, try to escape (move randomly)
        hp_ratio = stats['hp'] / max(1, stats['max_hp'])
        if hp_ratio < 0.2:
            # Move in a random direction to escape
            escape_action = np.random.randint(1, 9)  # Movement actions
            return (escape_action, 0.9)
        
        # Rule 2: If damaged recently, be cautious
        if hasattr(self, 'last_hp') and stats['hp'] < self.last_hp:
            # We took damage, maybe retreat
            if hp_ratio < 0.5:
                return (np.random.randint(1, 9), 0.7)
        
        # Rule 3: If we see items nearby and HP is okay, pick them up
        if hp_ratio > 0.5:
            item_pos = self._find_nearby_items(observation)
            if item_pos is not None:
                dy, dx = item_pos
                # If item is right here, pick it up
                if dy == 0 and dx == 0:
                    return (10, 0.95)  # Pickup action
                # Otherwise, move towards it
                if abs(dy) > abs(dx):
                    action = 1 if dy < 0 else 3  # North or South
                else:
                    action = 2 if dx > 0 else 4  # East or West
                return (action, 0.6)
        
        # Rule 4: Basic exploration - prefer moving to searching
        # If not in danger and no specific goal, explore
        if not self._check_danger(observation, stats) and hp_ratio > 0.6:
            # Random exploration with slight preference for forward movement
            if np.random.random() < 0.7:
                return (np.random.randint(1, 9), 0.5)
        
        # No strong rule applies
        return None
    
    def act(self, observation: Dict[str, Any]) -> int:
        """
        Select an action using hybrid approach.
        
        Args:
            observation: Current game state
            
        Returns:
            Action index
        """
        # Extract statistics
        stats = self._get_stats(observation)
        
        # Try rule-based decision first
        rule_result = self._rule_based_action(observation, stats)
        
        if rule_result is not None:
            action, confidence = rule_result
            if confidence >= self.rule_confidence_threshold:
                self.rule_decisions += 1
                self.last_hp = stats['hp']
                return action
        
        # Use neural network for complex decisions
        self.network_decisions += 1
        
        state = self._process_observation(observation)
        state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
        
        with torch.no_grad():
            action_probs = self.policy_net(state_tensor)
            action = torch.multinomial(action_probs, 1).item()
        
        self.last_hp = stats['hp']
        return action
    
    def reset(self):
        """Reset at the start of a new episode."""
        super().reset()
        self.last_hp = 100
    
    def save(self, path: str):
        """Save agent state."""
        torch.save({
            'policy_net_state_dict': self.policy_net.state_dict(),
            'episode_count': self.episode_count,
            'total_steps': self.total_steps,
        }, path)
        print(f"Hybrid agent saved to {path}")
    
    def load(self, path: str):
        """Load agent state."""
        checkpoint = torch.load(path, map_location=self.device)
        self.policy_net.load_state_dict(checkpoint['policy_net_state_dict'])
        self.episode_count = checkpoint['episode_count']
        self.total_steps = checkpoint['total_steps']
        print(f"Hybrid agent loaded from {path}")
    
    def get_stats(self) -> Dict[str, Any]:
        """Get agent statistics."""
        stats = super().get_stats()
        total_decisions = self.rule_decisions + self.network_decisions
        stats.update({
            'rule_decisions': self.rule_decisions,
            'network_decisions': self.network_decisions,
            'rule_ratio': self.rule_decisions / max(1, total_decisions),
        })
        return stats
    
    def __repr__(self):
        total = self.rule_decisions + self.network_decisions
        rule_pct = 100 * self.rule_decisions / max(1, total)
        return f"HybridAgent(rules={rule_pct:.1f}%, network={100-rule_pct:.1f}%)"
