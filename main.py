"""
NetBoss - Main entry point for running NetHack agents.

Usage examples:
    python main.py --agent random --episodes 10
    python main.py --agent rl --episodes 100 --train
    python main.py --agent llm --episodes 5
    python main.py --agent hybrid --episodes 20
"""

import argparse
import os
import sys
from pathlib import Path
from dotenv import load_dotenv

from agents import RandomAgent, RLAgent, LLMAgent, HybridAgent
from utils import make_nethack_env, Visualizer, StateParser


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description='NetBoss - NetHack Agent Framework',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    
    # Agent selection
    parser.add_argument(
        '--agent',
        type=str,
        choices=['random', 'rl', 'llm', 'hybrid'],
        default='random',
        help='Type of agent to run'
    )
    
    # Training parameters
    parser.add_argument(
        '--episodes',
        type=int,
        default=10,
        help='Number of episodes to run'
    )
    
    parser.add_argument(
        '--max-steps',
        type=int,
        default=5000,
        help='Maximum steps per episode'
    )
    
    parser.add_argument(
        '--train',
        action='store_true',
        help='Enable training mode (for RL agents)'
    )
    
    # Model management
    parser.add_argument(
        '--load',
        type=str,
        default=None,
        help='Path to load model checkpoint from'
    )
    
    parser.add_argument(
        '--save-dir',
        type=str,
        default='checkpoints',
        help='Directory to save checkpoints'
    )
    
    parser.add_argument(
        '--save-freq',
        type=int,
        default=100,
        help='Save checkpoint every N episodes'
    )
    
    # Visualization
    parser.add_argument(
        '--render',
        action='store_true',
        help='Render the game (warning: slow)'
    )
    
    parser.add_argument(
        '--save-replay',
        action='store_true',
        help='Save ttyrec replay files'
    )
    
    parser.add_argument(
        '--plot',
        action='store_true',
        help='Plot training progress at the end'
    )
    
    # Agent-specific configs
    parser.add_argument(
        '--learning-rate',
        type=float,
        default=1e-4,
        help='Learning rate (RL agents)'
    )
    
    parser.add_argument(
        '--epsilon',
        type=float,
        default=1.0,
        help='Initial epsilon for exploration (RL agents)'
    )
    
    parser.add_argument(
        '--llm-model',
        type=str,
        default='gpt-3.5-turbo',
        help='LLM model to use (llm agent)'
    )
    
    # Misc
    parser.add_argument(
        '--seed',
        type=int,
        default=None,
        help='Random seed'
    )
    
    parser.add_argument(
        '--verbose',
        action='store_true',
        help='Print detailed information'
    )
    
    return parser.parse_args()


def create_agent(agent_type, env, config):
    """
    Create an agent of the specified type.
    
    Args:
        agent_type: Type of agent ('random', 'rl', 'llm', 'hybrid')
        env: NetHack environment
        config: Configuration dictionary
        
    Returns:
        Agent instance
    """
    action_space = env.action_space
    observation_space = env.observation_space
    
    if agent_type == 'random':
        return RandomAgent(action_space, observation_space, config)
    
    elif agent_type == 'rl':
        return RLAgent(action_space, observation_space, config)
    
    elif agent_type == 'llm':
        return LLMAgent(action_space, observation_space, config)
    
    elif agent_type == 'hybrid':
        return HybridAgent(action_space, observation_space, config)
    
    else:
        raise ValueError(f"Unknown agent type: {agent_type}")


def run_episode(env, agent, max_steps, verbose=False):
    """
    Run a single episode.
    
    Args:
        env: NetHack environment
        agent: Agent to run
        max_steps: Maximum steps per episode
        verbose: Whether to print detailed info
        
    Returns:
        Tuple of (total_reward, steps, final_score)
    """
    obs = env.reset()
    agent.reset()
    
    total_reward = 0
    steps = 0
    done = False
    
    while not done and steps < max_steps:
        # Agent selects action
        action = agent.act(obs, total_reward, done)
        
        # Environment step
        obs, reward, done, info = env.step(action)
        
        total_reward += reward
        steps += 1
        
        # Verbose output
        if verbose and steps % 100 == 0:
            state_desc = StateParser.get_full_state_description(obs)
            print(f"  Step {steps}: {state_desc}")
    
    # Final stats
    final_score = 0
    if 'blstats' in obs:
        stats = StateParser.parse_blstats(obs['blstats'])
        final_score = stats.get('score', 0)
    
    return total_reward, steps, final_score


def main():
    """Main entry point."""
    # Load environment variables
    load_dotenv()
    
    # Parse arguments
    args = parse_args()
    
    print("="*60)
    print("NetBoss - NetHack Agent Framework")
    print("="*60)
    print(f"Agent Type: {args.agent}")
    print(f"Episodes: {args.episodes}")
    print(f"Training Mode: {args.train if args.agent == 'rl' else 'N/A'}")
    print("="*60 + "\n")
    
    # Create save directory
    save_dir = Path(args.save_dir)
    save_dir.mkdir(exist_ok=True)
    
    # Create environment
    print("Creating NetHack environment...")
    env = make_nethack_env(
        render_mode='human' if args.render else None,
        save_ttyrec=args.save_replay,
        savedir=str(save_dir / 'replays') if args.save_replay else None,
        max_episode_steps=args.max_steps
    )
    print()
    
    # Agent configuration
    config = {
        'learning_rate': args.learning_rate,
        'epsilon_start': args.epsilon,
        'model': args.llm_model
    }
    
    # Create agent
    print(f"Creating {args.agent} agent...")
    agent = create_agent(args.agent, env, config)
    
    # Load checkpoint if specified
    if args.load:
        print(f"Loading checkpoint from {args.load}...")
        agent.load(args.load)
    
    # Set training/eval mode
    if hasattr(agent, 'train_mode') and hasattr(agent, 'eval_mode'):
        if args.train:
            agent.train_mode()
            print("Training mode enabled")
        else:
            agent.eval_mode()
            print("Evaluation mode enabled")
    
    print()
    
    # Visualizer for tracking progress
    visualizer = Visualizer()
    
    # Run episodes
    print(f"Running {args.episodes} episodes...\n")
    
    try:
        for episode in range(args.episodes):
            print(f"Episode {episode + 1}/{args.episodes}")
            
            # Run episode
            reward, steps, score = run_episode(
                env, agent, args.max_steps, verbose=args.verbose
            )
            
            # Record statistics
            visualizer.add_episode(reward, steps, score)
            
            # Print episode summary
            print(f"  Reward: {reward:.2f} | Steps: {steps} | Score: {score}")
            
            # Print agent stats
            if args.verbose:
                stats = agent.get_stats()
                print(f"  Agent Stats: {stats}")
            
            print()
            
            # Save checkpoint periodically
            if hasattr(agent, 'save') and args.train and (episode + 1) % args.save_freq == 0:
                checkpoint_path = save_dir / f'{args.agent}_episode_{episode + 1}.pth'
                agent.save(str(checkpoint_path))
        
        # Final summary
        print("\n" + "="*60)
        print("COMPLETED!")
        print("="*60)
        visualizer.print_summary()
        
        # Save final model
        if hasattr(agent, 'save') and args.train:
            final_path = save_dir / f'{args.agent}_final.pth'
            agent.save(str(final_path))
        
        # Save LLM decisions if applicable
        if args.agent == 'llm' and hasattr(agent, 'save_decisions'):
            decisions_path = save_dir / 'llm_decisions.json'
            agent.save_decisions(str(decisions_path))
        
        # Plot results
        if args.plot:
            plot_path = save_dir / f'{args.agent}_training_plot.png'
            visualizer.plot_training_progress(str(plot_path))
        
    except KeyboardInterrupt:
        print("\n\nInterrupted by user. Saving progress...")
        visualizer.print_summary()
        
        if hasattr(agent, 'save') and args.train:
            interrupt_path = save_dir / f'{args.agent}_interrupted.pth'
            agent.save(str(interrupt_path))
    
    except Exception as e:
        print(f"\nError occurred: {e}")
        import traceback
        traceback.print_exc()
    
    finally:
        env.close()
        print("\nEnvironment closed. Goodbye!")


if __name__ == '__main__':
    main()

