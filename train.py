"""
Training script for RL agents.
"""

import argparse
import os
import sys
from datetime import datetime
import numpy as np
from tqdm import tqdm

try:
    from torch.utils.tensorboard import SummaryWriter
    TENSORBOARD_AVAILABLE = True
except ImportError:
    TENSORBOARD_AVAILABLE = False
    print("Warning: TensorBoard not available. Install with: pip install tensorboard")

from agents import DQNAgent, HybridAgent
from utils import make_nethack_env
from configs import DEFAULT_CONFIG


def train(
    agent_type: str,
    num_episodes: int,
    checkpoint_dir: str,
    log_dir: str,
    save_frequency: int = 100,
    log_frequency: int = 10,
    character: str = None,
    resume_checkpoint: str = None
):
    """
    Train an RL agent.
    
    Args:
        agent_type: Type of agent ('rl' or 'hybrid')
        num_episodes: Number of training episodes
        checkpoint_dir: Directory to save checkpoints
        log_dir: Directory for TensorBoard logs
        save_frequency: Save checkpoint every N episodes
        log_frequency: Log stats every N episodes
        character: NetHack character
        resume_checkpoint: Path to checkpoint to resume from
    """
    # Create directories
    os.makedirs(checkpoint_dir, exist_ok=True)
    os.makedirs(log_dir, exist_ok=True)
    
    # Create environment
    character = character or DEFAULT_CONFIG['character']
    print(f"Creating NetHack environment (character: {character})...")
    
    try:
        env = make_nethack_env(character=character)
    except ImportError as e:
        print(f"\nError: {e}")
        print("\nPlease install NLE first:")
        print("  pip install nle")
        sys.exit(1)
    
    # Create agent
    print(f"Creating {agent_type} agent...")
    
    if agent_type in ['rl', 'dqn']:
        agent = DQNAgent(
            env.action_space.n,
            env.observation_space,
            **DEFAULT_CONFIG['dqn']
        )
    elif agent_type == 'hybrid':
        agent = HybridAgent(
            env.action_space.n,
            env.observation_space,
            **DEFAULT_CONFIG['hybrid']
        )
    else:
        print(f"Error: Agent type '{agent_type}' does not support training")
        sys.exit(1)
    
    # Resume from checkpoint if provided
    if resume_checkpoint and os.path.exists(resume_checkpoint):
        print(f"Resuming from checkpoint: {resume_checkpoint}")
        agent.load(resume_checkpoint)
        start_episode = agent.episode_count
    else:
        start_episode = 0
    
    # Create TensorBoard writer
    if TENSORBOARD_AVAILABLE:
        timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        writer = SummaryWriter(os.path.join(log_dir, f"{agent_type}_{timestamp}"))
        print(f"TensorBoard logging to: {log_dir}")
        print(f"  Run: tensorboard --logdir={log_dir}")
    else:
        writer = None
    
    # Training loop
    print(f"\nTraining for {num_episodes} episodes...")
    print("=" * 80)
    
    best_reward = -float('inf')
    episode_rewards = []
    
    for episode in tqdm(range(start_episode, start_episode + num_episodes), desc="Training"):
        # Reset environment and agent
        observation = env.reset()
        agent.reset()
        
        episode_reward = 0
        episode_steps = 0
        episode_loss = []
        done = False
        
        # Run episode
        while not done:
            # Select action
            action = agent.act(observation)
            
            # Take step
            next_observation, reward, done, info = env.step(action)
            
            # Update agent
            metrics = agent.update(observation, action, reward, next_observation, done, info)
            
            # Track metrics
            if metrics and 'loss' in metrics:
                episode_loss.append(metrics['loss'])
            
            episode_reward += reward
            episode_steps += 1
            observation = next_observation
        
        # Store episode reward
        episode_rewards.append(episode_reward)
        
        # Get episode stats
        stats = {}
        if 'blstats' in observation:
            blstats = observation['blstats']
            stats['depth'] = int(blstats[12]) if len(blstats) > 12 else 0
            stats['gold'] = int(blstats[13]) if len(blstats) > 13 else 0
            stats['experience'] = int(blstats[18]) if len(blstats) > 18 else 0
        
        # Log to TensorBoard
        if writer and episode % log_frequency == 0:
            writer.add_scalar('Episode/Reward', episode_reward, episode)
            writer.add_scalar('Episode/Steps', episode_steps, episode)
            
            if episode_loss:
                writer.add_scalar('Training/Loss', np.mean(episode_loss), episode)
            
            agent_stats = agent.get_stats()
            for key, value in agent_stats.items():
                if isinstance(value, (int, float)):
                    writer.add_scalar(f'Agent/{key}', value, episode)
            
            for key, value in stats.items():
                writer.add_scalar(f'Game/{key}', value, episode)
        
        # Print progress
        if episode % log_frequency == 0:
            recent_rewards = episode_rewards[-log_frequency:]
            avg_reward = np.mean(recent_rewards)
            
            print(f"\nEpisode {episode}:")
            print(f"  Reward: {episode_reward:.1f} (avg: {avg_reward:.1f})")
            print(f"  Steps: {episode_steps}")
            print(f"  Depth: {stats.get('depth', 0)}, Gold: {stats.get('gold', 0)}")
            
            if episode_loss:
                print(f"  Loss: {np.mean(episode_loss):.4f}")
            
            print(f"  Agent: {agent}")
        
        # Save checkpoint
        if episode % save_frequency == 0 and episode > 0:
            checkpoint_path = os.path.join(checkpoint_dir, f"{agent_type}_ep{episode}.pth")
            agent.save(checkpoint_path)
            print(f"  Checkpoint saved: {checkpoint_path}")
        
        # Save best model
        if episode_reward > best_reward:
            best_reward = episode_reward
            best_path = os.path.join(checkpoint_dir, f"{agent_type}_best.pth")
            agent.save(best_path)
    
    # Save final model
    final_path = os.path.join(checkpoint_dir, f"{agent_type}_final.pth")
    agent.save(final_path)
    print(f"\nFinal model saved: {final_path}")
    print(f"Best model saved: {best_path} (reward: {best_reward:.1f})")
    
    # Close resources
    if writer:
        writer.close()
    env.close()
    
    print("\nTraining complete!")
    print("=" * 80)


def main():
    """Main function."""
    parser = argparse.ArgumentParser(description='Train NetHack RL agents')
    parser.add_argument('--agent', type=str, default='rl',
                       choices=['rl', 'dqn', 'hybrid'],
                       help='Agent type to train')
    parser.add_argument('--episodes', type=int, default=1000,
                       help='Number of training episodes')
    parser.add_argument('--checkpoint-dir', type=str, default='checkpoints',
                       help='Directory to save checkpoints')
    parser.add_argument('--log-dir', type=str, default='logs',
                       help='Directory for TensorBoard logs')
    parser.add_argument('--save-frequency', type=int, default=100,
                       help='Save checkpoint every N episodes')
    parser.add_argument('--log-frequency', type=int, default=10,
                       help='Log stats every N episodes')
    parser.add_argument('--character', type=str, default=None,
                       help='NetHack character')
    parser.add_argument('--resume', type=str, default=None,
                       help='Path to checkpoint to resume from')
    
    args = parser.parse_args()
    
    train(
        agent_type=args.agent,
        num_episodes=args.episodes,
        checkpoint_dir=args.checkpoint_dir,
        log_dir=args.log_dir,
        save_frequency=args.save_frequency,
        log_frequency=args.log_frequency,
        character=args.character,
        resume_checkpoint=args.resume
    )


if __name__ == '__main__':
    main()

