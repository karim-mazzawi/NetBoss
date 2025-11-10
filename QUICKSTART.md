# Quick Start Guide

## Installation

1. **Install Python dependencies:**
```bash
cd f:\projects\NetBoss
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

2. **For LLM Agent, create a `.env` file:**
```bash
copy .env.example .env
```
Then edit `.env` and add your OpenAI API key.

## Running Agents

### Random Agent (Baseline)
```bash
python main.py --agent random --episodes 10
```

### Reinforcement Learning Agent

**Training:**
```bash
python main.py --agent rl --episodes 500 --train --save-freq 50
```

**Evaluation:**
```bash
python main.py --agent rl --episodes 10 --load checkpoints/rl_final.pth
```

### LLM Agent
```bash
python main.py --agent llm --episodes 5
```
Note: This uses OpenAI API and will incur costs!

### Hybrid Agent
```bash
python main.py --agent hybrid --episodes 20
```

## Additional Options

### Render Game (Slow)
```bash
python main.py --agent random --episodes 1 --render
```

### Save Replays
```bash
python main.py --agent hybrid --episodes 5 --save-replay
```

### Plot Training Progress
```bash
python main.py --agent rl --episodes 100 --train --plot
```

### Verbose Mode
```bash
python main.py --agent random --episodes 5 --verbose
```

## Troubleshooting

### NLE Installation Issues
If NLE fails to install, you may need to install dependencies first:
- On Windows: Install Visual Studio Build Tools
- On Linux: `sudo apt-get install cmake build-essential`

### CUDA for RL Agent
The RL agent will automatically use CUDA if available. To check:
```python
import torch
print(torch.cuda.is_available())
```

## Next Steps

1. **Experiment with hyperparameters** - Edit the config in `main.py` or pass via command line
2. **Improve reward shaping** - Modify `utils/environment.py`
3. **Add new agent types** - Create new agent classes in `agents/`
4. **Better state representations** - Enhance `utils/state_parser.py`

## Performance Expectations

- **Random Agent**: ~50-100 turns
- **RL Agent (untrained)**: Similar to random
- **RL Agent (trained 1M steps)**: ~500-1000 turns
- **LLM Agent**: Variable, but can show intelligent behavior
- **Hybrid Agent**: ~200-500 turns

NetHack is extremely difficult - even state-of-the-art agents struggle!

## Resources

- [NLE Documentation](https://github.com/facebookresearch/nle)
- [NetHack Wiki](https://nethackwiki.com/)
- [NetHack Guide for Beginners](https://nethackwiki.com/wiki/Guidebook)

