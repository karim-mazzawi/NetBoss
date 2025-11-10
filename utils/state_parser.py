"""
State Parser - Utilities to interpret NetHack game state.
"""

import numpy as np
from typing import Dict, Any, Tuple


class StateParser:
    """
    Parse and interpret NetHack observations.
    Provides helper methods to extract meaningful information from raw observations.
    """
    
    # NetHack glyph ranges (approximate)
    GLYPH_RANGES = {
        'monster': (381, 955),
        'item': (3851, 4381),
        'dungeon': (2359, 2434),
        'trap': (2402, 2424),
        'player': 0,
    }
    
    # Hunger states
    HUNGER_STATES = {
        (0, 150): "Fainting",
        (150, 350): "Weak",
        (350, 1000): "Hungry",
        (1000, 1500): "Normal",
        (1500, 2000): "Satiated",
        (2000, float('inf')): "Oversatiated"
    }
    
    def __init__(self):
        pass
    
    @staticmethod
    def parse_blstats(blstats: np.ndarray) -> Dict[str, Any]:
        """
        Parse bottom line stats.
        
        Format: [x, y, monster_num, strength, dex, con, int, wis, cha,
                 score, hp, maxhp, depth, gold, energy, maxenergy, ac,
                 level, exp, time, hunger]
        
        Args:
            blstats: Array of bottom line statistics
            
        Returns:
            Dictionary with parsed stats
        """
        if len(blstats) < 21:
            return {}
        
        return {
            'position': (int(blstats[0]), int(blstats[1])),
            'x': int(blstats[0]),
            'y': int(blstats[1]),
            'strength': int(blstats[3]),
            'dexterity': int(blstats[4]),
            'constitution': int(blstats[5]),
            'intelligence': int(blstats[6]),
            'wisdom': int(blstats[7]),
            'charisma': int(blstats[8]),
            'score': int(blstats[9]),
            'hp': int(blstats[10]),
            'max_hp': int(blstats[11]),
            'hp_ratio': blstats[10] / max(1, blstats[11]),
            'dungeon_level': int(blstats[12]),
            'gold': int(blstats[13]),
            'energy': int(blstats[14]),
            'max_energy': int(blstats[15]),
            'armor_class': int(blstats[16]),
            'experience_level': int(blstats[17]),
            'experience': int(blstats[18]),
            'time': int(blstats[19]),
            'hunger': int(blstats[20]),
            'hunger_state': StateParser._get_hunger_state(blstats[20])
        }
    
    @staticmethod
    def _get_hunger_state(hunger_value: int) -> str:
        """Get hunger state description from value."""
        for (low, high), state in StateParser.HUNGER_STATES.items():
            if low <= hunger_value < high:
                return state
        return "Unknown"
    
    @staticmethod
    def parse_message(message) -> str:
        """
        Parse message from observation.
        
        Args:
            message: Message bytes or string
            
        Returns:
            Decoded message string
        """
        if isinstance(message, bytes):
            return message.decode('ascii', errors='ignore').strip()
        elif isinstance(message, str):
            return message.strip()
        return ""
    
    @staticmethod
    def get_nearby_entities(
        glyphs: np.ndarray,
        position: Tuple[int, int],
        radius: int = 3
    ) -> Dict[str, list]:
        """
        Find entities near player position.
        
        Args:
            glyphs: Glyph array from observation
            position: Player (x, y) position
            radius: Search radius
            
        Returns:
            Dictionary with lists of nearby monsters, items, etc.
        """
        x, y = position
        h, w = glyphs.shape
        
        entities = {
            'monsters': [],
            'items': [],
            'traps': []
        }
        
        for dy in range(-radius, radius + 1):
            for dx in range(-radius, radius + 1):
                nx, ny = x + dx, y + dy
                
                if 0 <= ny < h and 0 <= nx < w:
                    glyph = glyphs[ny, nx]
                    
                    # Check glyph type
                    if StateParser.GLYPH_RANGES['monster'][0] <= glyph <= StateParser.GLYPH_RANGES['monster'][1]:
                        entities['monsters'].append((nx, ny, glyph))
                    elif StateParser.GLYPH_RANGES['item'][0] <= glyph <= StateParser.GLYPH_RANGES['item'][1]:
                        entities['items'].append((nx, ny, glyph))
                    elif StateParser.GLYPH_RANGES['trap'][0] <= glyph <= StateParser.GLYPH_RANGES['trap'][1]:
                        entities['traps'].append((nx, ny, glyph))
        
        return entities
    
    @staticmethod
    def get_full_state_description(observation: Dict) -> str:
        """
        Create comprehensive text description of game state.
        
        Args:
            observation: Full NLE observation
            
        Returns:
            Human-readable state description
        """
        parts = []
        
        # Parse stats
        if 'blstats' in observation:
            stats = StateParser.parse_blstats(observation['blstats'])
            parts.append(f"Level {stats.get('dungeon_level', '?')}")
            parts.append(f"HP: {stats.get('hp', '?')}/{stats.get('max_hp', '?')}")
            parts.append(f"XP Level: {stats.get('experience_level', '?')}")
            parts.append(f"Gold: {stats.get('gold', 0)}")
            
            hunger = stats.get('hunger_state', 'Normal')
            if hunger != 'Normal':
                parts.append(f"Status: {hunger}")
        
        # Parse message
        if 'message' in observation:
            msg = StateParser.parse_message(observation['message'])
            if msg:
                parts.append(f"Last message: {msg}")
        
        # Nearby entities
        if 'glyphs' in observation and 'blstats' in observation:
            stats = StateParser.parse_blstats(observation['blstats'])
            position = stats.get('position', (0, 0))
            entities = StateParser.get_nearby_entities(observation['glyphs'], position)
            
            if entities['monsters']:
                parts.append(f"Monsters nearby: {len(entities['monsters'])}")
            if entities['items']:
                parts.append(f"Items nearby: {len(entities['items'])}")
        
        return " | ".join(parts)
    
    @staticmethod
    def is_dangerous_situation(observation: Dict) -> bool:
        """
        Determine if the current situation is dangerous.
        
        Args:
            observation: NLE observation
            
        Returns:
            True if situation appears dangerous
        """
        if 'blstats' not in observation or 'glyphs' not in observation:
            return False
        
        stats = StateParser.parse_blstats(observation['blstats'])
        
        # Low HP is dangerous
        if stats.get('hp_ratio', 1.0) < 0.3:
            position = stats.get('position', (0, 0))
            entities = StateParser.get_nearby_entities(observation['glyphs'], position, radius=2)
            
            # Especially dangerous if monsters are nearby
            if entities['monsters']:
                return True
        
        # Very hungry is dangerous
        if stats.get('hunger', 1000) < 200:
            return True
        
        return False

