"""
Visualizer - Tools for visualizing NetHack gameplay and statistics.
"""

import numpy as np
import matplotlib.pyplot as plt
from typing import List, Dict, Any
from pathlib import Path


class Visualizer:
    """Visualization utilities for NetHack agents."""
    
    def __init__(self):
        self.episode_rewards = []
        self.episode_lengths = []
        self.episode_scores = []
    
    def add_episode(self, reward: float, length: int, score: float = 0):
        """Record episode statistics."""
        self.episode_rewards.append(reward)
        self.episode_lengths.append(length)
        self.episode_scores.append(score)
    
    def plot_training_progress(self, save_path: str = None, window: int = 10):
        """
        Plot training progress over episodes.
        
        Args:
            save_path: Path to save the plot
            window: Moving average window size
        """
        fig, axes = plt.subplots(3, 1, figsize=(10, 12))
        
        # Plot rewards
        axes[0].plot(self.episode_rewards, alpha=0.3, label='Episode Reward')
        if len(self.episode_rewards) >= window:
            moving_avg = self._moving_average(self.episode_rewards, window)
            axes[0].plot(moving_avg, label=f'{window}-Episode Moving Average')
        axes[0].set_xlabel('Episode')
        axes[0].set_ylabel('Reward')
        axes[0].set_title('Episode Rewards Over Time')
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)
        
        # Plot episode lengths
        axes[1].plot(self.episode_lengths, alpha=0.3, label='Episode Length')
        if len(self.episode_lengths) >= window:
            moving_avg = self._moving_average(self.episode_lengths, window)
            axes[1].plot(moving_avg, label=f'{window}-Episode Moving Average')
        axes[1].set_xlabel('Episode')
        axes[1].set_ylabel('Steps')
        axes[1].set_title('Episode Length Over Time')
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)
        
        # Plot scores
        axes[2].plot(self.episode_scores, alpha=0.3, label='Episode Score')
        if len(self.episode_scores) >= window:
            moving_avg = self._moving_average(self.episode_scores, window)
            axes[2].plot(moving_avg, label=f'{window}-Episode Moving Average')
        axes[2].set_xlabel('Episode')
        axes[2].set_ylabel('Score')
        axes[2].set_title('Game Score Over Time')
        axes[2].legend()
        axes[2].grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"Training plot saved to {save_path}")
        else:
            plt.show()
        
        plt.close()
    
    @staticmethod
    def _moving_average(data: List[float], window: int) -> np.ndarray:
        """Calculate moving average."""
        if len(data) < window:
            return np.array(data)
        return np.convolve(data, np.ones(window)/window, mode='valid')
    
    def print_summary(self):
        """Print summary statistics."""
        if not self.episode_rewards:
            print("No episodes recorded yet.")
            return
        
        print("\n" + "="*50)
        print("TRAINING SUMMARY")
        print("="*50)
        print(f"Total Episodes: {len(self.episode_rewards)}")
        print(f"\nRewards:")
        print(f"  Mean: {np.mean(self.episode_rewards):.2f}")
        print(f"  Std:  {np.std(self.episode_rewards):.2f}")
        print(f"  Min:  {np.min(self.episode_rewards):.2f}")
        print(f"  Max:  {np.max(self.episode_rewards):.2f}")
        
        print(f"\nEpisode Lengths:")
        print(f"  Mean: {np.mean(self.episode_lengths):.2f}")
        print(f"  Min:  {np.min(self.episode_lengths)}")
        print(f"  Max:  {np.max(self.episode_lengths)}")
        
        if any(self.episode_scores):
            print(f"\nScores:")
            print(f"  Mean: {np.mean(self.episode_scores):.2f}")
            print(f"  Max:  {np.max(self.episode_scores):.2f}")
        
        # Last 10 episodes
        if len(self.episode_rewards) >= 10:
            print(f"\nLast 10 Episodes:")
            print(f"  Mean Reward: {np.mean(self.episode_rewards[-10:]):.2f}")
            print(f"  Mean Length: {np.mean(self.episode_lengths[-10:]):.2f}")
        
        print("="*50 + "\n")
    
    @staticmethod
    def render_glyphs_as_ascii(glyphs: np.ndarray, max_lines: int = 21) -> str:
        """
        Convert glyph array to ASCII representation.
        
        Args:
            glyphs: Glyph array from observation
            max_lines: Maximum lines to display
            
        Returns:
            ASCII string representation
        """
        # This is simplified - proper conversion requires glyph-to-char mapping
        # For now, just show a basic representation
        h, w = glyphs.shape
        lines = []
        
        for i in range(min(h, max_lines)):
            line = ""
            for j in range(w):
                glyph = glyphs[i, j]
                # Very basic mapping
                if glyph == 0:
                    line += " "
                elif glyph < 100:
                    line += "."
                elif 381 <= glyph <= 955:
                    line += "M"  # Monster
                else:
                    line += "#"
            lines.append(line)
        
        return "\n".join(lines)

