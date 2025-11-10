# NetBoss - NetHack Agent Framework

A comprehensive framework for developing and experimenting with different types of NetHack-playing agents.

## Overview

This project provides multiple agent implementations for playing NetHack:

1. **Random Agent** - Baseline agent that takes random actions
2. **Reinforcement Learning Agent** - DQN-based deep RL agent
3. **LLM-Powered Agent** - Uses language models to make decisions
4. **Hybrid/Rule-Based Agent** - Combines heuristics with learned behavior

## Installation

### Prerequisites

- Python 3.8 or higher
- Git

### Setup

1. Clone this repository:
```bash
git clone <your-repo-url>
cd NetBoss
```

2. Create a virtual environment:
```bash
python -m venv venv
```

3. Activate the virtual environment:
- Windows: `venv\Scripts\activate`
- Linux/Mac: `source venv/bin/activate`

4. Install dependencies:
```bash
pip install -r requirements.txt
```

### For LLM Agent

Create a `.env` file in the root directory:
```
OPENAI_API_KEY=your_api_key_here
```

## Usage

### Run a specific agent:

```bash
# Random agent
python main.py --agent random --episodes 10

# RL agent (training)
python main.py --agent rl --episodes 1000 --train

# RL agent (evaluation)
python main.py --agent rl --episodes 10 --load checkpoints/best_model.pth

# LLM agent
python main.py --agent llm --episodes 5

# Hybrid agent
python main.py --agent hybrid --episodes 10
```

### Additional Options:

```bash
# Render the game
python main.py --agent random --episodes 1 --render

# Save replay
python main.py --agent rl --episodes 1 --save-replay

# Custom save directory
python main.py --agent rl --train --save-dir my_models
```

## Project Structure

```
NetBoss/
├── agents/
│   ├── __init__.py
│   ├── base_agent.py        # Abstract base class
│   ├── random_agent.py      # Random baseline
│   ├── rl_agent.py          # Deep RL (DQN)
│   ├── llm_agent.py         # LLM-powered
│   └── hybrid_agent.py      # Rule-based + learning
├── utils/
│   ├── __init__.py
│   ├── environment.py       # Environment wrappers
│   ├── state_parser.py      # Parse game state
│   └── visualizer.py        # Visualization utilities
├── main.py                  # Main entry point
├── requirements.txt
├── .env.example
└── README.md
```

## Agent Descriptions

### Random Agent
A baseline agent that selects actions uniformly at random. Useful for:
- Understanding the environment
- Establishing baseline performance
- Testing the environment setup

### RL Agent (DQN)
Deep Q-Network agent that learns through experience:
- Uses convolutional neural networks for screen observations
- Experience replay for stable learning
- Epsilon-greedy exploration
- Target network for stable Q-learning

### LLM Agent
Uses large language models to make decisions:
- Converts game state to text description
- Queries LLM for next action
- Can follow complex strategies
- Interpretable decision-making

### Hybrid Agent
Combines rule-based heuristics with learning:
- Hard-coded rules for basic tasks (eating, fighting)
- ML for complex decision-making
- Best of both worlds approach
- Sample efficient

## Training Tips

### For RL Agents:
- Start with small networks and simple observations
- Use reward shaping to guide learning
- Monitor training with TensorBoard: `tensorboard --logdir runs/`
- Be patient - NetHack is very challenging!

### For LLM Agents:
- API costs can add up - use carefully
- Consider caching decisions for similar states
- Prompt engineering is crucial
- Use smaller models (GPT-3.5) for experimentation

## Performance Benchmarks

NetHack is notoriously difficult. Here are realistic expectations:

- **Random Agent**: ~50-100 turns, rarely survives Dungeon Level 2
- **RL Agent** (untrained): Similar to random
- **RL Agent** (trained 1M steps): ~500-1000 turns, occasional Level 3-4
- **LLM Agent**: Varies greatly, can show intelligent behavior but costly
- **Hybrid Agent**: Best balance of performance and efficiency

## Contributing

Contributions are welcome! Some ideas:
- New agent architectures
- Better reward shaping
- Improved state representations
- Performance optimizations

## Resources

- [NetHack Learning Environment](https://github.com/facebookresearch/nle)
- [NetHack Wiki](https://nethackwiki.com/)
- [MiniHack](https://github.com/facebookresearch/minihack) - Simplified tasks

## License

MIT License - feel free to use and modify!

## Acknowledgments

- Facebook Research for NLE
- NetHack DevTeam for the game
- The NetHack community

