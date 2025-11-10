"""
Evaluation script for trained agents.
"""

import argparse
import os
import sys
import json
import numpy as np
from tqdm import tqdm

from agents import RandomAgent, DQNAgent, HybridAgent
from utils import make_nethack_env, GameVisualizer
from configs import DEFAULT_CONFIG


def evaluate(
    agent,
    env,
    num_episodes: int,
    render: bool = False,
    save_results: bool = True,
    results_file: str = None
):
    """
    Evaluate an agent.
    
    Args:
        agent: Agent to evaluate
        env: NetHack environment
        num_episodes: Number of evaluation episodes
        render: Whether to render game
        save_results: Whether to save results to file
        results_file: Path to save results
        
    Returns:
        Dictionary of evaluation metrics
    """
    visualizer = GameVisualizer() if render else None
    
    all_stats = []
    
    print(f"\nEvaluating agent for {num_episodes} episodes...")
    print("=" * 80)
    
    for episode in tqdm(range(num_episodes), desc="Evaluation"):
        observation = env.reset()
        agent.reset()
        
        episode_reward = 0
        episode_steps = 0
        done = False
        
        while not done:
            if render and visualizer:
                visualizer.render_to_console(observation)
            
            action = agent.act(observation)
            next_observation, reward, done, info = env.step(action)
            
            episode_reward += reward
            episode_steps += 1
            observation = next_observation
        
        # Collect episode stats
        stats = {
            'episode': episode + 1,
            'reward': episode_reward,
            'steps': episode_steps,
        }
        
        if 'blstats' in observation:
            blstats = observation['blstats']
            stats['depth'] = int(blstats[12]) if len(blstats) > 12 else 0
            stats['gold'] = int(blstats[13]) if len(blstats) > 13 else 0
            stats['experience'] = int(blstats[18]) if len(blstats) > 18 else 0
            stats['hp'] = int(blstats[10]) if len(blstats) > 10 else 0
        
        all_stats.append(stats)
        
        # Print episode summary
        print(f"\nEpisode {episode + 1}: "
              f"Reward={stats['reward']:.1f}, "
              f"Steps={stats['steps']}, "
              f"Depth={stats.get('depth', 0)}, "
              f"Gold={stats.get('gold', 0)}")
    
    # Calculate aggregate statistics
    rewards = [s['reward'] for s in all_stats]
    steps = [s['steps'] for s in all_stats]
    depths = [s.get('depth', 0) for s in all_stats]
    golds = [s.get('gold', 0) for s in all_stats]
    
    results = {
        'num_episodes': num_episodes,
        'agent': str(agent),
        'rewards': {
            'mean': float(np.mean(rewards)),
            'std': float(np.std(rewards)),
            'min': float(np.min(rewards)),
            'max': float(np.max(rewards)),
            'median': float(np.median(rewards)),
        },
        'steps': {
            'mean': float(np.mean(steps)),
            'std': float(np.std(steps)),
            'min': int(np.min(steps)),
            'max': int(np.max(steps)),
        },
        'depth': {
            'mean': float(np.mean(depths)),
            'max': int(np.max(depths)),
        },
        'gold': {
            'mean': float(np.mean(golds)),
            'max': int(np.max(golds)),
        },
        'episode_stats': all_stats,
    }
    
    # Print summary
    print("\n" + "=" * 80)
    print("EVALUATION RESULTS")
    print("=" * 80)
    print(f"Agent: {agent}")
    print(f"Episodes: {num_episodes}\n")
    
    print("Rewards:")
    print(f"  Mean:   {results['rewards']['mean']:.2f}")
    print(f"  Median: {results['rewards']['median']:.2f}")
    print(f"  Std:    {results['rewards']['std']:.2f}")
    print(f"  Min:    {results['rewards']['min']:.2f}")
    print(f"  Max:    {results['rewards']['max']:.2f}\n")
    
    print("Steps:")
    print(f"  Mean: {results['steps']['mean']:.1f}")
    print(f"  Std:  {results['steps']['std']:.1f}\n")
    
    print(f"Max Depth: {results['depth']['max']}")
    print(f"Avg Depth: {results['depth']['mean']:.1f}\n")
    
    print(f"Max Gold: {results['gold']['max']}")
    print(f"Avg Gold: {results['gold']['mean']:.1f}")
    
    print("=" * 80)
    
    # Save results
    if save_results and results_file:
        os.makedirs(os.path.dirname(results_file), exist_ok=True)
        with open(results_file, 'w') as f:
            json.dump(results, f, indent=2)
        print(f"\nResults saved to: {results_file}")
    
    return results


def main():
    """Main function."""
    parser = argparse.ArgumentParser(description='Evaluate NetHack agents')
    parser.add_argument('--agent', type=str, required=True,
                       choices=['random', 'rl', 'dqn', 'hybrid'],
                       help='Agent type to evaluate')
    parser.add_argument('--checkpoint', type=str, default=None,
                       help='Path to checkpoint (required for RL/Hybrid agents)')
    parser.add_argument('--episodes', type=int, default=100,
                       help='Number of evaluation episodes')
    parser.add_argument('--render', action='store_true',
                       help='Render game to console')
    parser.add_argument('--character', type=str, default=None,
                       help='NetHack character')
    parser.add_argument('--results-dir', type=str, default='results',
                       help='Directory to save results')
    parser.add_argument('--seed', type=int, default=None,
                       help='Random seed')
    
    args = parser.parse_args()
    
    # Set random seed
    if args.seed is not None:
        np.random.seed(args.seed)
    
    # Create environment
    character = args.character or DEFAULT_CONFIG['character']
    print(f"Creating NetHack environment (character: {character})...")
    
    try:
        env = make_nethack_env(character=character)
    except ImportError as e:
        print(f"\nError: {e}")
        print("\nPlease install NLE first:")
        print("  pip install nle")
        sys.exit(1)
    
    # Create agent
    print(f"Creating {args.agent} agent...")
    
    if args.agent == 'random':
        agent = RandomAgent(env.action_space.n, env.observation_space)
    elif args.agent in ['rl', 'dqn']:
        if not args.checkpoint:
            print("Error: --checkpoint is required for RL agent")
            sys.exit(1)
        agent = DQNAgent(
            env.action_space.n,
            env.observation_space,
            **DEFAULT_CONFIG['dqn']
        )
        agent.load(args.checkpoint)
    elif args.agent == 'hybrid':
        if not args.checkpoint:
            print("Error: --checkpoint is required for Hybrid agent")
            sys.exit(1)
        agent = HybridAgent(
            env.action_space.n,
            env.observation_space,
            **DEFAULT_CONFIG['hybrid']
        )
        agent.load(args.checkpoint)
    else:
        print(f"Error: Unknown agent type: {args.agent}")
        sys.exit(1)
    
    # Determine results filename
    if args.checkpoint:
        checkpoint_name = os.path.splitext(os.path.basename(args.checkpoint))[0]
        results_file = os.path.join(args.results_dir, f"{checkpoint_name}_results.json")
    else:
        results_file = os.path.join(args.results_dir, f"{args.agent}_results.json")
    
    # Run evaluation
    results = evaluate(
        agent=agent,
        env=env,
        num_episodes=args.episodes,
        render=args.render,
        save_results=True,
        results_file=results_file
    )
    
    env.close()


if __name__ == '__main__':
    main()

