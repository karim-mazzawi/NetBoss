"""
NetBoss Agent Package
Contains various agent implementations for playing NetHack.
"""

from agents.base_agent import BaseAgent
from agents.random_agent import RandomAgent
from agents.rl_agent import DQNAgent

# Import LLM and Hybrid agents conditionally
try:
    from agents.llm_agent import LLMAgent
    LLM_AVAILABLE = True
except ImportError as e:
    print(f"Warning: LLM agent not available: {e}")
    LLMAgent = None
    LLM_AVAILABLE = False

from agents.hybrid_agent import HybridAgent

__all__ = [
    'BaseAgent',
    'RandomAgent',
    'DQNAgent',
    'LLMAgent',
    'HybridAgent',
]
