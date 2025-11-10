"""
Default configuration for NetBoss agents.
"""

DEFAULT_CONFIG = {
    # Environment settings
    'character': 'mon-hum-neu-mal',  # Monk (good starting character)
    'max_episode_steps': 10000,
    
    # Training settings
    'num_episodes': 1000,
    'save_frequency': 100,  # Save checkpoint every N episodes
    'log_frequency': 10,    # Log stats every N episodes
    
    # DQN Agent settings
    'dqn': {
        'learning_rate': 0.0001,
        'gamma': 0.99,
        'epsilon_start': 1.0,
        'epsilon_end': 0.01,
        'epsilon_decay': 0.995,
        'batch_size': 64,
        'buffer_size': 100000,
        'target_update': 1000,
    },
    
    # LLM Agent settings
    'llm': {
        'model': 'gpt-4-turbo-preview',
        'temperature': 0.7,
        'max_history': 5,
    },
    
    # Hybrid Agent settings
    'hybrid': {
        'rule_confidence_threshold': 0.7,
    },
    
    # Paths
    'checkpoint_dir': 'checkpoints',
    'log_dir': 'logs',
    'results_dir': 'results',
}

