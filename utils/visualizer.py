"""
Visualization utilities for NetHack game state.
"""

import numpy as np
from typing import Dict, Any, Optional
import os


class GameVisualizer:
    """
    Visualizes NetHack game state.
    Can render to console or save as images.
    """
    
    # Basic glyph to ASCII mapping (simplified)
    GLYPH_MAP = {
        range(0, 34): ' ',  # Floor/terrain
        range(34, 35): '|',  # Wall vertical
        range(35, 36): '-',  # Wall horizontal
        range(36, 37): '+',  # Door
        range(37, 38): '#',  # Corridor
    }
    
    def __init__(self, save_dir: Optional[str] = None):
        """
        Initialize visualizer.
        
        Args:
            save_dir: Directory to save visualizations (optional)
        """
        self.save_dir = save_dir
        if save_dir and not os.path.exists(save_dir):
            os.makedirs(save_dir)
    
    def render_to_console(self, observation: Dict[str, Any], show_stats: bool = True):
        """
        Render game state to console.
        
        Args:
            observation: Game observation
            show_stats: Whether to show character stats
        """
        print("\n" + "=" * 80)
        
        # Render stats
        if show_stats and 'blstats' in observation:
            self._render_stats(observation['blstats'])
        
        # Render message
        if 'message' in observation:
            msg = bytes(observation['message']).decode('ascii', errors='ignore').strip()
            if msg:
                print(f"Message: {msg}")
                print("-" * 80)
        
        # Render glyphs (game screen)
        if 'glyphs' in observation:
            self._render_glyphs(observation['glyphs'])
        
        print("=" * 80)
    
    def _render_stats(self, blstats: np.ndarray):
        """Render character statistics."""
        if len(blstats) < 22:
            print("Stats: [Not available]")
            return
            
        hp = blstats[10]
        max_hp = blstats[11]
        depth = blstats[12]
        gold = blstats[13]
        exp_level = blstats[18]
        
        print(f"HP: {hp}/{max_hp} | Depth: {depth} | Gold: {gold} | XP Level: {exp_level}")
        print("-" * 80)
    
    def _render_glyphs(self, glyphs: np.ndarray):
        """
        Render glyphs as ASCII art.
        
        Args:
            glyphs: Glyph array from observation
        """
        # NetHack glyphs are complex; we'll use a simplified rendering
        # Just show the raw structure
        
        height, width = glyphs.shape
        
        # Convert glyphs to simple ASCII
        ascii_map = {
            0: ' ',   # Nothing
        }
        
        # Print a subset if too large
        display_height = min(height, 21)
        display_width = min(width, 79)
        
        for y in range(display_height):
            line = ""
            for x in range(display_width):
                glyph = glyphs[y, x]
                
                # Simplified glyph rendering
                if glyph == 0:
                    char = ' '
                elif glyph < 34:  # Floor
                    char = '.'
                elif 34 <= glyph < 70:  # Walls, doors
                    char = '#'
                elif 381 <= glyph < 650:  # Monsters
                    char = 'M'
                elif glyph > 4000:  # Items
                    char = '%'
                else:
                    char = '?'
                    
                line += char
            print(line)
    
    def get_stats_dict(self, observation: Dict[str, Any]) -> Dict[str, Any]:
        """
        Extract statistics as a dictionary.
        
        Args:
            observation: Game observation
            
        Returns:
            Dictionary of statistics
        """
        stats = {}
        
        if 'blstats' in observation:
            blstats = observation['blstats']
            if len(blstats) >= 22:
                stats = {
                    'hp': int(blstats[10]),
                    'max_hp': int(blstats[11]),
                    'depth': int(blstats[12]),
                    'gold': int(blstats[13]),
                    'exp_level': int(blstats[18]),
                    'exp_points': int(blstats[19]),
                    'armor_class': int(blstats[16]),
                    'strength': int(blstats[1]),
                }
        
        if 'message' in observation:
            msg = bytes(observation['message']).decode('ascii', errors='ignore').strip()
            stats['message'] = msg
        
        return stats
    
    def save_frame(self, observation: Dict[str, Any], episode: int, step: int):
        """
        Save current frame to disk.
        
        Args:
            observation: Game observation
            episode: Episode number
            step: Step number
        """
        if self.save_dir is None:
            return
        
        # Save as numpy array
        if 'glyphs' in observation:
            filename = os.path.join(self.save_dir, f"ep{episode}_step{step}.npy")
            np.save(filename, observation['glyphs'])
