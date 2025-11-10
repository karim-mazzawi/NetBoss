"""
Hybrid Agent - Combines rule-based heuristics with learned behavior.
"""

import numpy as np
from typing import Dict, Any, Optional
from .base_agent import BaseAgent


class HybridAgent(BaseAgent):
    """
    Hybrid agent that combines:
    - Hard-coded heuristics for basic survival (eating, fleeing)
    - Simple strategy rules (exploration, item pickup)
    - Random exploration with slight bias
    
    This approach is more sample-efficient than pure RL and more
    practical than LLM-based agents.
    """
    
    def __init__(self, action_space, observation_space, config=None):
        super().__init__(action_space, observation_space, config)
        
        # Configuration
        self.exploration_rate = self.config.get('exploration_rate', 0.3)
        self.hunger_threshold = self.config.get('hunger_threshold', 500)
        self.low_hp_threshold = self.config.get('low_hp_threshold', 0.3)
        
        # State tracking
        self.last_hp = None
        self.last_position = None
        self.stuck_counter = 0
        self.exploration_bias = None
        
        # Statistics
        self.total_reward = 0.0
        self.episode_rewards = []
        self.rule_activations = {
            'eat': 0,
            'flee': 0,
            'search': 0,
            'explore': 0,
            'random': 0
        }
    
    def act(self, observation: Dict, reward: float = 0.0, done: bool = False) -> int:
        """
        Select action using hybrid heuristics.
        
        Priority order:
        1. Emergency rules (low HP, starving)
        2. Tactical rules (monsters nearby, items)
        3. Strategic rules (exploration)
        4. Random exploration
        
        Args:
            observation: Current game state
            reward: Reward from previous action
            done: Whether episode is done
            
        Returns:
            Selected action
        """
        self.step_count += 1
        self.total_reward += reward
        
        if done:
            self.episode_rewards.append(self.total_reward)
            self.total_reward = 0.0
            return 0
        
        # Extract game state
        state = self._extract_state(observation)
        
        # Rule 1: Eat if hungry
        action = self._check_hunger_rule(state)
        if action is not None:
            self.rule_activations['eat'] += 1
            return action
        
        # Rule 2: Flee if low HP and monster nearby
        action = self._check_flee_rule(state)
        if action is not None:
            self.rule_activations['flee'] += 1
            return action
        
        # Rule 3: Search if stuck or in corridor
        action = self._check_search_rule(state)
        if action is not None:
            self.rule_activations['search'] += 1
            return action
        
        # Rule 4: Biased exploration
        action = self._exploration_strategy(state)
        if action is not None:
            self.rule_activations['explore'] += 1
            return action
        
        # Default: Random action
        self.rule_activations['random'] += 1
        return self.action_space.sample()
    
    def _extract_state(self, observation: Dict) -> Dict[str, Any]:
        """Extract relevant state information."""
        state = {}
        
        # Character stats from blstats
        if 'blstats' in observation:
            stats = observation['blstats']
            if len(stats) >= 21:
                state['x'] = stats[0]
                state['y'] = stats[1]
                state['hp'] = stats[10]
                state['max_hp'] = stats[11]
                state['depth'] = stats[12]
                state['gold'] = stats[13]
                state['hunger'] = stats[20]
                state['hp_ratio'] = stats[10] / max(1, stats[11])
        
        # Surroundings
        if 'glyphs' in observation:
            state['glyphs'] = observation['glyphs']
        
        # Message
        if 'message' in observation:
            msg = observation['message']
            if isinstance(msg, bytes):
                msg = msg.decode('ascii', errors='ignore')
            state['message'] = msg
        
        return state
    
    def _check_hunger_rule(self, state: Dict) -> Optional[int]:
        """Rule: Eat if hungry."""
        hunger = state.get('hunger', 1000)
        
        # If very hungry, try to eat
        if hunger < self.hunger_threshold:
            # Action 'e' for eat is typically around index 6
            # In practice, you'd need to open inventory and select food
            # For simplicity, we'll use the 'eat' action if available
            return 6  # Eat action
        
        return None
    
    def _check_flee_rule(self, state: Dict) -> Optional[int]:
        """Rule: Flee if low HP and in danger."""
        hp_ratio = state.get('hp_ratio', 1.0)
        
        if hp_ratio < self.low_hp_threshold:
            # Check for nearby monsters
            if 'glyphs' in state:
                glyphs = state['glyphs']
                y, x = state.get('y', 11), state.get('x', 40)
                
                if self._monsters_nearby(glyphs, y, x):
                    # Try to move away from danger
                    # Choose a random movement direction (preferably away)
                    move_actions = [0, 1, 2, 3]  # n, s, e, w
                    return np.random.choice(move_actions)
        
        return None
    
    def _check_search_rule(self, state: Dict) -> Optional[int]:
        """Rule: Search if stuck or suspecting secret door."""
        current_pos = (state.get('x', 0), state.get('y', 0))
        
        # Check if position hasn't changed
        if self.last_position == current_pos:
            self.stuck_counter += 1
        else:
            self.stuck_counter = 0
        
        self.last_position = current_pos
        
        # If stuck for several turns, search
        if self.stuck_counter > 5:
            self.stuck_counter = 0
            return 5  # Search action
        
        return None
    
    def _exploration_strategy(self, state: Dict) -> Optional[int]:
        """Rule: Biased exploration strategy."""
        # Use exploration with slight bias toward unexplored areas
        if np.random.random() > self.exploration_rate:
            # Maintain direction for a bit
            if self.exploration_bias is None or np.random.random() < 0.2:
                # Choose new direction
                self.exploration_bias = np.random.choice([0, 1, 2, 3])
            
            return self.exploration_bias
        
        return None
    
    def _monsters_nearby(self, glyphs, y: int, x: int, radius: int = 3) -> bool:
        """Check if there are monsters nearby."""
        h, w = glyphs.shape
        
        for dy in range(-radius, radius + 1):
            for dx in range(-radius, radius + 1):
                ny, nx = y + dy, x + dx
                if 0 <= ny < h and 0 <= nx < w:
                    glyph = glyphs[ny, nx]
                    # Monster glyphs range (approximate)
                    if 381 <= glyph <= 955:
                        return True
        
        return False
    
    def reset(self):
        """Reset for new episode."""
        super().reset()
        self.total_reward = 0.0
        self.last_hp = None
        self.last_position = None
        self.stuck_counter = 0
        self.exploration_bias = None
    
    def get_stats(self) -> Dict[str, Any]:
        """Return agent statistics."""
        stats = super().get_stats()
        total_activations = sum(self.rule_activations.values())
        
        rule_percentages = {
            k: (v / total_activations * 100) if total_activations > 0 else 0
            for k, v in self.rule_activations.items()
        }
        
        stats.update({
            'mean_reward': np.mean(self.episode_rewards) if self.episode_rewards else 0.0,
            'rule_usage': rule_percentages,
            'agent_type': 'hybrid'
        })
        return stats

