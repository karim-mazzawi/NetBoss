"""
Main entry point for running NetHack agents.
"""

import argparse
import os
import sys
from typing import Dict, Any
import numpy as np
from tqdm import tqdm

from agents import RandomAgent, DQNAgent, HybridAgent
try:
    from agents import LLMAgent
    LLM_AVAILABLE = True
except ImportError:
    LLMAgent = None
    LLM_AVAILABLE = False
from utils import make_nethack_env, GameVisualizer
from configs import DEFAULT_CONFIG


def create_agent(agent_type: str, action_space: int, observation_space: Any, **kwargs):
    """
    Create an agent based on type.
    
    Args:
        agent_type: Type of agent ('random', 'rl', 'llm', 'hybrid')
        action_space: Number of actions
        observation_space: Observation space
        **kwargs: Additional arguments for agent
        
    Returns:
        Agent instance
    """
    if agent_type == 'random':
        return RandomAgent(action_space, observation_space)
    elif agent_type == 'rl' or agent_type == 'dqn':
        return DQNAgent(action_space, observation_space, **kwargs)
    elif agent_type == 'llm':
        if not LLM_AVAILABLE or LLMAgent is None:
            raise ImportError("LLM agent requires: pip install openai python-dotenv")
        return LLMAgent(action_space, observation_space, **kwargs)
    elif agent_type == 'hybrid':
        return HybridAgent(action_space, observation_space, **kwargs)
    else:
        raise ValueError(f"Unknown agent type: {agent_type}")


def run_episode(env, agent, visualizer=None, render=False, max_steps=None):
    """
    Run a single episode.
    
    Args:
        env: NetHack environment
        agent: Agent to run
        visualizer: Optional visualizer
        render: Whether to render to console
        max_steps: Maximum steps (None for no limit)
        
    Returns:
        Episode statistics
    """
    observation = env.reset()
    agent.reset()
    
    episode_reward = 0
    episode_steps = 0
    done = False
    
    while not done:
        # Render if requested
        if render and visualizer:
            visualizer.render_to_console(observation)
        
        # Select action
        action = agent.act(observation)
        
        # Take step
        next_observation, reward, done, info = env.step(action)
        
        # Update agent
        agent.update(observation, action, reward, next_observation, done, info)
        
        # Update stats
        episode_reward += reward
        episode_steps += 1
        observation = next_observation
        
        # Check max steps
        if max_steps and episode_steps >= max_steps:
            break
    
    # Get final stats
    stats = {
        'reward': episode_reward,
        'steps': episode_steps,
        'score': info.get('episode', {}).get('r', episode_reward),
    }
    
    # Add blstats if available
    if 'blstats' in observation:
        blstats = observation['blstats']
        stats['depth'] = int(blstats[12]) if len(blstats) > 12 else 0
        stats['gold'] = int(blstats[13]) if len(blstats) > 13 else 0
        stats['experience'] = int(blstats[18]) if len(blstats) > 18 else 0
    
    return stats


def main():
    """Main function."""
    parser = argparse.ArgumentParser(description='Run NetHack agents')
    parser.add_argument('--agent', type=str, default='random',
                       choices=['random', 'rl', 'dqn', 'llm', 'hybrid'],
                       help='Agent type to use')
    parser.add_argument('--episodes', type=int, default=5,
                       help='Number of episodes to run')
    parser.add_argument('--max-steps', type=int, default=None,
                       help='Maximum steps per episode')
    parser.add_argument('--render', action='store_true',
                       help='Render game to console')
    parser.add_argument('--checkpoint', type=str, default=None,
                       help='Path to checkpoint to load (for RL/Hybrid agents)')
    parser.add_argument('--character', type=str, default=None,
                       help='NetHack character (e.g., mon-hum-neu-mal)')
    parser.add_argument('--seed', type=int, default=None,
                       help='Random seed')
    
    args = parser.parse_args()
    
    # Set random seed
    if args.seed is not None:
        np.random.seed(args.seed)
    
    # Create environment
    character = args.character or DEFAULT_CONFIG['character']
    max_episode_steps = args.max_steps or DEFAULT_CONFIG['max_episode_steps']
    
    print(f"Creating NetHack environment (character: {character})...")
    try:
        env = make_nethack_env(
            character=character,
            max_episode_steps=max_episode_steps
        )
    except ImportError as e:
        print(f"\nError: {e}")
        print("\nPlease install NLE first:")
        print("  pip install nle")
        sys.exit(1)
    
    # Create agent
    print(f"Creating {args.agent} agent...")
    
    agent_kwargs = {}
    if args.agent in ['rl', 'dqn']:
        agent_kwargs = DEFAULT_CONFIG['dqn']
    elif args.agent == 'llm':
        agent_kwargs = DEFAULT_CONFIG['llm']
    elif args.agent == 'hybrid':
        agent_kwargs = DEFAULT_CONFIG['hybrid']
    
    try:
        agent = create_agent(
            args.agent,
            env.action_space.n,
            env.observation_space,
            **agent_kwargs
        )
    except Exception as e:
        print(f"\nError creating agent: {e}")
        sys.exit(1)
    
    # Load checkpoint if provided
    if args.checkpoint and hasattr(agent, 'load'):
        print(f"Loading checkpoint from {args.checkpoint}...")
        agent.load(args.checkpoint)
    
    # Create visualizer
    visualizer = GameVisualizer() if args.render else None
    
    # Run episodes
    print(f"\nRunning {args.episodes} episodes...")
    print("=" * 80)
    
    all_stats = []
    
    for episode in tqdm(range(args.episodes), desc="Episodes"):
        stats = run_episode(
            env,
            agent,
            visualizer=visualizer,
            render=args.render,
            max_steps=args.max_steps
        )
        
        all_stats.append(stats)
        
        # Print episode summary
        print(f"\nEpisode {episode + 1}: "
              f"Reward={stats['reward']:.1f}, "
              f"Steps={stats['steps']}, "
              f"Depth={stats.get('depth', 0)}, "
              f"Gold={stats.get('gold', 0)}")
        
        # Print agent stats
        agent_stats = agent.get_stats()
        if agent_stats:
            print(f"  Agent: {agent}")
            for key, value in agent_stats.items():
                if isinstance(value, float):
                    print(f"    {key}: {value:.3f}")
                else:
                    print(f"    {key}: {value}")
    
    # Print summary statistics
    print("\n" + "=" * 80)
    print("SUMMARY STATISTICS")
    print("=" * 80)
    
    rewards = [s['reward'] for s in all_stats]
    steps = [s['steps'] for s in all_stats]
    depths = [s.get('depth', 0) for s in all_stats]
    golds = [s.get('gold', 0) for s in all_stats]
    
    print(f"Total Episodes: {len(all_stats)}")
    print(f"\nRewards:")
    print(f"  Mean: {np.mean(rewards):.2f}")
    print(f"  Std:  {np.std(rewards):.2f}")
    print(f"  Min:  {np.min(rewards):.2f}")
    print(f"  Max:  {np.max(rewards):.2f}")
    
    print(f"\nSteps:")
    print(f"  Mean: {np.mean(steps):.1f}")
    print(f"  Std:  {np.std(steps):.1f}")
    
    print(f"\nMax Depth Reached:")
    print(f"  Mean: {np.mean(depths):.1f}")
    print(f"  Max:  {np.max(depths)}")
    
    print(f"\nGold Collected:")
    print(f"  Mean: {np.mean(golds):.1f}")
    print(f"  Max:  {np.max(golds)}")
    
    print("=" * 80)
    
    env.close()


if __name__ == '__main__':
    main()
