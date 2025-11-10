"""
LLM-Powered Agent - Uses language models to make decisions based on game state.
"""

import os
import json
from typing import Dict, Any, List
from .base_agent import BaseAgent

try:
    from openai import OpenAI
    OPENAI_AVAILABLE = True
except ImportError:
    OPENAI_AVAILABLE = False


class LLMAgent(BaseAgent):
    """
    Agent that uses a Large Language Model to make decisions.
    
    This agent:
    - Converts game state to text description
    - Queries LLM for the best action
    - Can follow complex strategies
    - Has interpretable decision-making
    
    Note: Requires OpenAI API key in .env file
    """
    
    # Common NetHack actions mapped to indices
    ACTION_MAP = {
        'north': 0, 'k': 0, 'up': 0,
        'south': 1, 'j': 1, 'down': 1,
        'east': 2, 'l': 2, 'right': 2,
        'west': 3, 'h': 3, 'left': 3,
        'wait': 4, '.': 4,
        'search': 5, 's': 5,
        'eat': 6, 'e': 6,
        'pick': 7, ',': 7,
        'inventory': 8, 'i': 8,
        'attack': 9,
    }
    
    def __init__(self, action_space, observation_space, config=None):
        super().__init__(action_space, observation_space, config)
        
        if not OPENAI_AVAILABLE:
            raise ImportError("OpenAI package not installed. Run: pip install openai")
        
        # Get API key
        api_key = os.getenv('OPENAI_API_KEY')
        if not api_key:
            raise ValueError("OPENAI_API_KEY not found in environment. Create a .env file with your API key.")
        
        self.client = OpenAI(api_key=api_key)
        self.model = self.config.get('model', 'gpt-3.5-turbo')
        self.max_tokens = self.config.get('max_tokens', 150)
        self.temperature = self.config.get('temperature', 0.7)
        
        # Conversation history for context
        self.conversation_history: List[Dict] = []
        self.max_history = self.config.get('max_history', 5)
        
        # Statistics
        self.total_reward = 0.0
        self.episode_rewards = []
        self.api_calls = 0
        self.decisions = []
        
    def _create_state_description(self, observation: Dict) -> str:
        """
        Convert NetHack observation to text description.
        
        Args:
            observation: NLE observation dictionary
            
        Returns:
            Human-readable text description of game state
        """
        description_parts = []
        
        # Character stats
        if 'blstats' in observation:
            stats = observation['blstats']
            # NLE blstats format: [x, y, monster_num, strength, dex, con, int, wis, cha, 
            #                      score, hp, maxhp, depth, gold, energy, maxenergy, ac, 
            #                      level, exp, time, hunger]
            if len(stats) >= 21:
                description_parts.append(f"HP: {stats[10]}/{stats[11]}")
                description_parts.append(f"Dungeon Level: {stats[12]}")
                description_parts.append(f"Gold: {stats[13]}")
                
                hunger_state = self._interpret_hunger(stats[20])
                if hunger_state:
                    description_parts.append(f"Hunger: {hunger_state}")
        
        # Recent message (if available)
        if 'message' in observation:
            msg = observation['message']
            if isinstance(msg, bytes):
                msg = msg.decode('ascii', errors='ignore').strip()
            elif isinstance(msg, str):
                msg = msg.strip()
            if msg:
                description_parts.append(f"Message: {msg}")
        
        # Surroundings (simplified - checking nearby glyphs)
        if 'glyphs' in observation:
            glyphs = observation['glyphs']
            center_y, center_x = 11, 40  # Approximate player position
            nearby_info = self._describe_surroundings(glyphs, center_y, center_x)
            if nearby_info:
                description_parts.append(f"Surroundings: {nearby_info}")
        
        return " | ".join(description_parts) if description_parts else "Starting in NetHack dungeon."
    
    def _interpret_hunger(self, hunger_value: int) -> str:
        """Interpret hunger state from value."""
        if hunger_value < 150:
            return "Fainting"
        elif hunger_value < 350:
            return "Weak"
        elif hunger_value < 1000:
            return "Hungry"
        elif hunger_value > 1500:
            return "Satiated"
        return ""
    
    def _describe_surroundings(self, glyphs, y: int, x: int, radius: int = 3) -> str:
        """Describe what's around the player."""
        # This is a simplified version - in practice you'd decode glyphs properly
        # For now, we'll just note if there are monsters or items nearby
        h, w = glyphs.shape
        monsters_nearby = False
        items_nearby = False
        
        for dy in range(-radius, radius + 1):
            for dx in range(-radius, radius + 1):
                ny, nx = y + dy, x + dx
                if 0 <= ny < h and 0 <= nx < w:
                    glyph = glyphs[ny, nx]
                    # Monster glyphs are typically in range 381-955
                    if 381 <= glyph <= 955:
                        monsters_nearby = True
                    # Item glyphs are typically in range 3851-4381
                    elif 3851 <= glyph <= 4381:
                        items_nearby = True
        
        notes = []
        if monsters_nearby:
            notes.append("enemies nearby")
        if items_nearby:
            notes.append("items nearby")
        
        return ", ".join(notes) if notes else "corridor"
    
    def _build_prompt(self, state_description: str) -> str:
        """Build the prompt for the LLM."""
        system_prompt = """You are an expert NetHack player. NetHack is a roguelike dungeon crawler where you must survive and descend through dungeons.

Your goal is to survive as long as possible and make progress through the dungeon.

Key strategies:
- Explore carefully and avoid unnecessary fights
- Manage your hunger - eat when hungry
- Search for secret doors and traps
- Pick up useful items
- Fight only when necessary or when you have the advantage

Available actions include:
- Movement: north, south, east, west (or k, j, l, h)
- wait (rest in place)
- search (find secret doors/traps)
- eat (when hungry)
- pick (pick up items)
- inventory (check items)
- attack (fight enemies)

Based on the current game state, choose the SINGLE BEST action. Respond with ONLY the action name, nothing else."""

        user_prompt = f"Current state: {state_description}\n\nWhat action should I take?"
        
        return system_prompt, user_prompt
    
    def act(self, observation: Dict, reward: float = 0.0, done: bool = False) -> int:
        """
        Use LLM to decide action based on game state.
        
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
            self.conversation_history = []
            return 0
        
        # Create state description
        state_desc = self._create_state_description(observation)
        
        # Build prompt
        system_prompt, user_prompt = self._build_prompt(state_desc)
        
        # Query LLM
        try:
            messages = [{"role": "system", "content": system_prompt}]
            
            # Add recent conversation history for context
            messages.extend(self.conversation_history[-self.max_history:])
            messages.append({"role": "user", "content": user_prompt})
            
            response = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                max_tokens=self.max_tokens,
                temperature=self.temperature
            )
            
            self.api_calls += 1
            
            # Extract action from response
            action_text = response.choices[0].message.content.strip().lower()
            
            # Store in history
            self.conversation_history.append({"role": "user", "content": user_prompt})
            self.conversation_history.append({"role": "assistant", "content": action_text})
            
            # Map text to action
            action = self._map_action(action_text)
            
            # Store decision
            self.decisions.append({
                'state': state_desc,
                'llm_response': action_text,
                'action': action,
                'reward': reward
            })
            
            return action
            
        except Exception as e:
            print(f"LLM API Error: {e}")
            # Fallback to random action
            return self.action_space.sample()
    
    def _map_action(self, action_text: str) -> int:
        """
        Map LLM text response to action integer.
        
        Args:
            action_text: Text response from LLM
            
        Returns:
            Action integer
        """
        action_text = action_text.lower().strip()
        
        # Try direct mapping
        for key, action_idx in self.ACTION_MAP.items():
            if key in action_text:
                return action_idx
        
        # Default to random if no match
        print(f"Unknown action '{action_text}', using random")
        return self.action_space.sample()
    
    def reset(self):
        """Reset for new episode."""
        super().reset()
        self.total_reward = 0.0
        self.conversation_history = []
    
    def get_stats(self) -> Dict[str, Any]:
        """Return agent statistics."""
        stats = super().get_stats()
        stats.update({
            'mean_reward': sum(self.episode_rewards) / len(self.episode_rewards) if self.episode_rewards else 0.0,
            'api_calls': self.api_calls,
            'avg_calls_per_episode': self.api_calls / max(1, len(self.episode_rewards)),
            'agent_type': 'llm'
        })
        return stats
    
    def save_decisions(self, path: str):
        """Save decision history for analysis."""
        with open(path, 'w') as f:
            json.dump(self.decisions, f, indent=2)
        print(f"Decisions saved to {path}")

