# NetBoss - NetHack Agent Framework

A comprehensive framework for experimenting with different AI agents that play NetHack, including reinforcement learning, LLM-powered, and hybrid approaches.

## Features

- **Multiple Agent Types**: Experiment with different approaches to playing NetHack
  - Random Baseline Agent
  - Reinforcement Learning Agent (DQN)
  - LLM-Powered Agent (GPT-based)
  - Hybrid Rule-Based Agent
  
- **Easy Experimentation**: Simple interface to switch between agents and compare performance
- **Extensible**: Easy to add your own custom agents
- **Monitoring**: TensorBoard integration for training visualization

## Project Structure

```
NetBoss/
├── agents/                 # Agent implementations
│   ├── base_agent.py      # Base agent interface
│   ├── random_agent.py    # Simple random baseline
│   ├── rl_agent.py        # Deep RL agent (DQN)
│   ├── llm_agent.py       # LLM-powered agent
│   └── hybrid_agent.py    # Rule-based + neural hybrid
├── utils/                  # Utility functions
│   ├── env_wrapper.py     # Environment wrappers
│   ├── replay_buffer.py   # Experience replay for RL
│   └── visualizer.py      # Game state visualization
├── configs/               # Configuration files
│   └── default_config.py  # Default hyperparameters
├── main.py               # Main entry point
├── train.py              # Training script for RL agents
├── evaluate.py           # Evaluation script
├── requirements.txt      # Python dependencies
└── README.md            # This file
```

## Installation

1. **Clone the repository**:
```bash
git clone <your-repo-url>
cd NetBoss
```

2. **Create a virtual environment** (recommended):
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. **Install dependencies**:
```bash
pip install -r requirements.txt
```

4. **For LLM-powered agent, set up your API key**:
Create a `.env` file in the project root:
```
OPENAI_API_KEY=your_api_key_here
```

## Quick Start

### Run a Random Agent
```bash
python main.py --agent random --episodes 5
```

### Run an LLM-Powered Agent
```bash
python main.py --agent llm --episodes 3
```

### Train a Reinforcement Learning Agent
```bash
python train.py --agent rl --episodes 10000
```

### Run a Hybrid Agent
```bash
python main.py --agent hybrid --episodes 5
```

### Evaluate an Agent
```bash
python evaluate.py --agent rl --checkpoint checkpoints/best_model.pth --episodes 100
```

## Agent Descriptions

### 1. Random Agent (`random_agent.py`)
A baseline agent that takes random actions. Useful for establishing a performance baseline.

### 2. RL Agent (`rl_agent.py`)
A Deep Q-Network (DQN) agent that learns through reinforcement learning. Features:
- Experience replay
- Target network
- Epsilon-greedy exploration
- TensorBoard logging

### 3. LLM Agent (`llm_agent.py`)
Uses GPT-4 or similar LLMs to make decisions based on game state descriptions. Features:
- Natural language reasoning
- Context-aware decision making
- Interpretable behavior

### 4. Hybrid Agent (`hybrid_agent.py`)
Combines rule-based logic with learned behaviors:
- Hand-crafted rules for common scenarios
- Neural network for complex decisions
- Best of both worlds approach

## NetHack Basics

NetHack is a complex roguelike game with:
- **Procedurally generated dungeons**
- **Permadeath** (game ends when character dies)
- **Rich action space** (100+ possible actions)
- **Partial observability** (fog of war)
- **Complex game mechanics** (hunger, inventory, combat, magic, etc.)

## Development

### Adding a New Agent

1. Create a new file in `agents/` directory
2. Inherit from `BaseAgent` class
3. Implement the `act()` method
4. Register the agent in `main.py`

Example:
```python
from agents.base_agent import BaseAgent

class MyCustomAgent(BaseAgent):
    def act(self, observation):
        # Your logic here
        return action
```

### Training Tips

- Start with small number of episodes to test
- Use TensorBoard to monitor training: `tensorboard --logdir=runs`
- Save checkpoints frequently
- NetHack is very hard - don't expect quick results!

## Performance Benchmarks

Expected performance (score after 1000 episodes):
- Random Agent: ~50-100
- RL Agent (untrained): ~50-100
- RL Agent (trained 10k episodes): ~200-500
- LLM Agent: Varies (200-1000+)
- Hybrid Agent: ~300-800

## Contributing

Feel free to add new agents, improve existing ones, or enhance the framework!

## Resources

- [NetHack Learning Environment (NLE)](https://github.com/facebookresearch/nle)
- [NetHack Wiki](https://nethackwiki.com/)
- [NLE Paper](https://arxiv.org/abs/2006.13760)

## License

MIT License - Feel free to use and modify as you wish!

## Troubleshooting

### Installation Issues
- Make sure you have Python 3.8+ installed
- On Windows, you may need Visual Studio Build Tools for NLE
- Try `pip install --upgrade pip` before installing requirements

### Runtime Issues
- If NLE crashes, try reinstalling: `pip uninstall nle && pip install nle`
- For GPU support with PyTorch, install CUDA-compatible version
- LLM agent requires valid API key in `.env` file

## Acknowledgments

Built on top of the excellent NetHack Learning Environment by Facebook Research.
