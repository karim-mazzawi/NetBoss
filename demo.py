"""
Demo script that works WITHOUT NLE installation.
This lets you test the agent logic while you install NLE.
"""

import argparse
import numpy as np
from typing import Dict, Any

print("=" * 80)
print("NetBoss Demo Mode - No NLE Required!")
print("This is a simplified demo to test agent logic without NetHack installation.")
print("=" * 80)
print()

from agents import RandomAgent, DQNAgent, HybridAgent
try:
    from agents import LLMAgent
    LLM_AVAILABLE = True
except ImportError:
    LLMAgent = None
    LLM_AVAILABLE = False


class MockNetHackEnv:
    """
    Mock environment that simulates NetHack observations
    without requiring NLE installation.
    """
    
    def __init__(self):
        self.action_space_n = 21  # Simplified action space
        self.step_count = 0
        self.max_steps = 100
        self.hp = 100
        self.max_hp = 100
        self.depth = 1
        self.gold = 0
        
    def reset(self):
        """Reset the environment."""
        self.step_count = 0
        self.hp = 100
        self.depth = 1
        self.gold = 0
        
        return self._get_observation()
    
    def step(self, action):
        """Take a step in the environment."""
        self.step_count += 1
        
        # Simulate some game dynamics
        reward = 0
        
        # Random events
        if np.random.random() < 0.1:  # 10% chance of combat
            damage = np.random.randint(1, 20)
            self.hp -= damage
            reward -= damage
            message = f"You take {damage} damage from a monster!"
        elif np.random.random() < 0.1:  # 10% chance of gold
            found_gold = np.random.randint(1, 50)
            self.gold += found_gold
            reward += found_gold * 0.1
            message = f"You found {found_gold} gold pieces!"
        elif np.random.random() < 0.05:  # 5% chance of descending
            self.depth += 1
            reward += 10
            message = f"You descend to dungeon level {self.depth}!"
        else:
            message = "You explore the dungeon..."
            reward -= 0.01  # Small penalty for time
        
        # Check if game is over
        done = self.hp <= 0 or self.step_count >= self.max_steps
        
        if done and self.hp <= 0:
            message = "You have died..."
            reward -= 100
        
        observation = self._get_observation()
        info = {'message': message}
        
        return observation, reward, done, info
    
    def _get_observation(self):
        """Create a mock observation similar to NLE."""
        # Create fake glyphs (21x79 grid like real NetHack)
        glyphs = np.random.randint(0, 50, (21, 79), dtype=np.int32)
        
        # Place "player" in center
        glyphs[10, 39] = 500
        
        # Create blstats (character statistics)
        blstats = np.zeros(26, dtype=np.int32)
        blstats[10] = self.hp  # Current HP
        blstats[11] = self.max_hp  # Max HP
        blstats[12] = self.depth  # Depth
        blstats[13] = self.gold  # Gold
        blstats[18] = max(1, self.depth)  # Experience level
        
        # Create message
        message = np.zeros(256, dtype=np.uint8)
        
        return {
            'glyphs': glyphs,
            'blstats': blstats,
            'message': message,
        }


def run_demo(agent_type: str, num_episodes: int = 3):
    """Run a demo with the mock environment."""
    
    print(f"Agent Type: {agent_type}")
    print(f"Episodes: {num_episodes}")
    print()
    
    # Create mock environment
    env = MockNetHackEnv()
    
    # Create observation space mock
    class MockObsSpace:
        pass
    obs_space = MockObsSpace()
    
    # Create agent
    print(f"Creating {agent_type} agent...")
    
    if agent_type == 'random':
        agent = RandomAgent(env.action_space_n, obs_space)
    elif agent_type in ['rl', 'dqn']:
        agent = DQNAgent(env.action_space_n, obs_space,
                        learning_rate=0.001, epsilon_start=1.0)
    elif agent_type == 'hybrid':
        agent = HybridAgent(env.action_space_n, obs_space)
    elif agent_type == 'llm':
        if not LLM_AVAILABLE or LLMAgent is None:
            print("Error: LLM agent requires: pip install openai python-dotenv")
            print("       Also need .env file with OPENAI_API_KEY")
            return
        agent = LLMAgent(env.action_space_n, obs_space)
    else:
        print(f"Unknown agent type: {agent_type}")
        return
    
    print(f"Agent created: {agent}")
    print()
    
    # Run episodes
    all_rewards = []
    all_steps = []
    all_depths = []
    all_golds = []
    
    for episode in range(num_episodes):
        print(f"\n{'='*80}")
        print(f"Episode {episode + 1}/{num_episodes}")
        print('='*80)
        
        obs = env.reset()
        agent.reset()
        
        episode_reward = 0
        done = False
        
        while not done:
            # Agent selects action
            action = agent.act(obs)
            
            # Environment steps
            next_obs, reward, done, info = env.step(action)
            
            # Agent learns (for RL agents)
            agent.update(obs, action, reward, next_obs, done, info)
            
            episode_reward += reward
            obs = next_obs
            
            # Print info
            if 'message' in info:
                print(f"  Step {env.step_count}: {info['message']}")
        
        # Episode summary
        print(f"\nEpisode {episode + 1} Results:")
        print(f"  Total Reward: {episode_reward:.2f}")
        print(f"  Steps: {env.step_count}")
        print(f"  Final HP: {env.hp}/{env.max_hp}")
        print(f"  Depth Reached: {env.depth}")
        print(f"  Gold Collected: {env.gold}")
        
        all_rewards.append(episode_reward)
        all_steps.append(env.step_count)
        all_depths.append(env.depth)
        all_golds.append(env.gold)
    
    # Final summary
    print(f"\n{'='*80}")
    print("DEMO SUMMARY")
    print('='*80)
    print(f"Agent: {agent}")
    print(f"Episodes: {num_episodes}")
    print(f"\nAverage Reward: {np.mean(all_rewards):.2f} ± {np.std(all_rewards):.2f}")
    print(f"Average Steps: {np.mean(all_steps):.1f}")
    print(f"Average Depth: {np.mean(all_depths):.1f}")
    print(f"Average Gold: {np.mean(all_golds):.1f}")
    print(f"\nMax Depth: {max(all_depths)}")
    print(f"Max Gold: {max(all_golds)}")
    print('='*80)
    
    print("\n✅ Demo completed successfully!")
    print("📦 This was a mock environment. Install NLE for real NetHack:")
    print("   pip install nle")
    print("   Then run: python main.py --agent random --episodes 3")


def main():
    parser = argparse.ArgumentParser(description='NetBoss Demo (No NLE Required)')
    parser.add_argument('--agent', type=str, default='random',
                       choices=['random', 'rl', 'dqn', 'hybrid', 'llm'],
                       help='Agent type to demo')
    parser.add_argument('--episodes', type=int, default=3,
                       help='Number of episodes to run')
    
    args = parser.parse_args()
    
    try:
        run_demo(args.agent, args.episodes)
    except KeyboardInterrupt:
        print("\n\nDemo interrupted by user.")
    except Exception as e:
        print(f"\nError: {e}")
        import traceback
        traceback.print_exc()


if __name__ == '__main__':
    main()

