"""
LLM-Powered Agent for NetHack.
Uses language models (GPT-4, etc.) to make decisions based on game state descriptions.
"""

import os
import numpy as np
from typing import Any, Dict, Optional
from dotenv import load_dotenv

from agents.base_agent import BaseAgent

# Load environment variables
load_dotenv()

try:
    from openai import OpenAI
    OPENAI_AVAILABLE = True
except ImportError:
    OPENAI_AVAILABLE = False
    print("Warning: openai package not installed. LLM agent will not work.")
    print("Install with: pip install openai")


class LLMAgent(BaseAgent):
    """
    Agent that uses Large Language Models to make decisions.
    
    The agent converts game state to natural language descriptions
    and asks the LLM to choose an action.
    """
    
    # NetHack action mapping (simplified)
    ACTION_NAMES = {
        0: "no-op",
        1: "move north",
        2: "move east", 
        3: "move south",
        4: "move west",
        5: "move northeast",
        6: "move southeast",
        7: "move southwest",
        8: "move northwest",
        9: "wait/search",
        10: "pickup item",
        11: "kick",
        12: "open door",
        13: "close door",
        14: "eat food",
        15: "wield weapon",
        16: "wear armor",
        17: "read scroll",
        18: "quaff potion",
        19: "zap wand",
        20: "apply tool",
    }
    
    def __init__(
        self, 
        action_space: int, 
        observation_space: Any,
        model: str = None,
        temperature: float = 0.7,
        max_history: int = 5
    ):
        """
        Initialize the LLM agent.
        
        Args:
            action_space: Number of possible actions
            observation_space: Observation space from environment
            model: LLM model to use (default from env var or gpt-4-turbo-preview)
            temperature: Sampling temperature for LLM
            max_history: Number of recent actions to include in context
        """
        super().__init__(action_space, observation_space)
        
        if not OPENAI_AVAILABLE:
            raise ImportError("openai package is required for LLM agent")
            
        # Initialize OpenAI client
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise ValueError("OPENAI_API_KEY not found in environment variables. "
                           "Please set it in .env file")
        
        self.client = OpenAI(api_key=api_key)
        self.model = model or os.getenv("LLM_MODEL", "gpt-4-turbo-preview")
        self.temperature = temperature
        
        # Action history for context
        self.max_history = max_history
        self.action_history = []
        
        # Statistics
        self.llm_calls = 0
        self.llm_errors = 0
        
    def _describe_game_state(self, observation: Dict[str, Any]) -> str:
        """
        Convert game observation to natural language description.
        
        Args:
            observation: Raw observation from environment
            
        Returns:
            Natural language description of game state
        """
        description = "Current NetHack Game State:\n\n"
        
        # Character stats
        if 'blstats' in observation:
            stats = observation['blstats']
            description += f"Your Character:\n"
            description += f"- Depth: Level {stats[12] if len(stats) > 12 else '?'}\n"
            description += f"- HP: {stats[10] if len(stats) > 10 else '?'}/{stats[11] if len(stats) > 11 else '?'}\n"
            description += f"- Experience: Level {stats[18] if len(stats) > 18 else '?'}\n"
            description += f"- Gold: {stats[13] if len(stats) > 13 else 0}\n"
            description += "\n"
        
        # Message (game feedback)
        if 'message' in observation:
            msg = bytes(observation['message']).decode('ascii', errors='ignore').strip()
            if msg:
                description += f"Last Message: {msg}\n\n"
        
        # Visible area description (simplified)
        if 'glyphs' in observation:
            glyphs = observation['glyphs']
            # Get center area around player
            center_y, center_x = glyphs.shape[0] // 2, glyphs.shape[1] // 2
            
            description += "Nearby surroundings (simplified):\n"
            # Check for monsters, items, walls, etc. in nearby area
            nearby = glyphs[max(0, center_y-2):center_y+3, max(0, center_x-2):center_x+3]
            
            # Simplified terrain detection
            has_wall = np.any((nearby >= 0) & (nearby < 50))
            has_monster = np.any((nearby >= 381) & (nearby < 650))
            has_item = np.any((nearby >= 4000))
            
            if has_monster:
                description += "- Monsters nearby! Be careful.\n"
            if has_item:
                description += "- Items on the ground nearby.\n"
            if has_wall:
                description += "- Walls or doors nearby.\n"
            description += "\n"
        
        # Recent action history
        if self.action_history:
            description += "Recent actions:\n"
            for action_name in self.action_history[-self.max_history:]:
                description += f"- {action_name}\n"
            description += "\n"
        
        return description
    
    def _get_available_actions(self) -> str:
        """
        Get a description of available actions.
        
        Returns:
            String describing available actions
        """
        actions = "Available actions:\n"
        for idx, name in sorted(self.ACTION_NAMES.items()):
            if idx < self.action_space:
                actions += f"{idx}: {name}\n"
        return actions
    
    def act(self, observation: Dict[str, Any]) -> int:
        """
        Select an action using the LLM.
        
        Args:
            observation: Current game state
            
        Returns:
            Action index
        """
        try:
            # Describe the game state
            state_description = self._describe_game_state(observation)
            available_actions = self._get_available_actions()
            
            # Create prompt for LLM
            system_prompt = """You are an expert NetHack player. NetHack is a roguelike dungeon crawler game.
Your goal is to survive, explore the dungeon, defeat monsters, collect items, and eventually retrieve the Amulet of Yendor.

Key strategies:
- Explore carefully and avoid unnecessary fights early on
- Pick up useful items and gold
- Watch your HP and retreat if low
- Search for hidden doors and traps
- Use your inventory wisely (food, potions, scrolls, weapons)
- Remember that NetHack is very difficult - play conservatively

You will be given the current game state and must choose the best action."""

            user_prompt = f"""{state_description}

{available_actions}

Based on the current situation, what is the best action to take?
Respond with ONLY the action number (0-{min(20, self.action_space-1)}). No explanation needed."""

            # Call LLM
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt}
                ],
                temperature=self.temperature,
                max_tokens=10
            )
            
            self.llm_calls += 1
            
            # Parse response
            action_text = response.choices[0].message.content.strip()
            
            # Extract number from response
            import re
            numbers = re.findall(r'\d+', action_text)
            if numbers:
                action = int(numbers[0])
                # Validate action
                if 0 <= action < self.action_space:
                    # Update history
                    action_name = self.ACTION_NAMES.get(action, f"action_{action}")
                    self.action_history.append(action_name)
                    if len(self.action_history) > self.max_history:
                        self.action_history.pop(0)
                    return action
            
            # If parsing failed, use a safe default (move randomly)
            print(f"Warning: Could not parse LLM response: {action_text}")
            return np.random.randint(1, 9)  # Random movement
            
        except Exception as e:
            self.llm_errors += 1
            print(f"Error in LLM agent: {e}")
            # Fallback to random movement
            return np.random.randint(1, 9)
    
    def reset(self):
        """Reset at the start of a new episode."""
        super().reset()
        self.action_history = []
    
    def get_stats(self) -> Dict[str, Any]:
        """
        Get agent statistics.
        
        Returns:
            Dictionary of statistics
        """
        stats = super().get_stats()
        stats.update({
            'llm_calls': self.llm_calls,
            'llm_errors': self.llm_errors,
            'llm_success_rate': (self.llm_calls - self.llm_errors) / max(1, self.llm_calls)
        })
        return stats
    
    def __repr__(self):
        return f"LLMAgent(model={self.model}, calls={self.llm_calls})"
