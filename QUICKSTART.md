# NetBoss Quick Start Guide

Get up and running with NetBoss in 5 minutes!

## Installation

1. **Clone or navigate to the project**:
```bash
cd f:\projects\NetBoss
```

2. **Create a virtual environment** (recommended):
```bash
python -m venv venv
venv\Scripts\activate  # On Windows
# source venv/bin/activate  # On Linux/Mac
```

3. **Install dependencies**:
```bash
pip install -r requirements.txt
```

## Try Each Agent in 1 Minute

### 1. Random Agent (Baseline)
The simplest agent - takes random actions.

```bash
python demo.py --agent random --episodes 3
```

### 2. LLM-Powered Agent (Most Intelligent)
Uses GPT-4 to make smart decisions.

**Setup**: Create a `.env` file and add your OpenAI API key:
```bash
# Create .env file and add: OPENAI_API_KEY=your_key_here
```

**Run**:
```bash
python demo.py --agent llm --episodes 3
```

### 3. Hybrid Agent (Rule-Based + Neural)
Combines hand-crafted rules with neural networks.

```bash
python demo.py --agent hybrid --episodes 3
```

### 4. Deep RL Agent (Learnable)
A DQN agent that learns through reinforcement learning.

```bash
python demo.py --agent rl --episodes 3
```

## Render the Game

See what's happening in the terminal:

```bash
python demo.py --agent llm --episodes 1 --render
```

## Next Steps

- **Customize agents**: Edit files in `agents/` directory
- **Try different characters**: Use `--character` flag (e.g., "wiz-elf-cha-mal")
- **Extend the framework**: Add your own agent by inheriting from `BaseAgent`
- **Read the full README**: Check `README.md` for detailed documentation

## Common Issues

**LLM agent not working**
- Check `.env` file has valid `OPENAI_API_KEY`
- Alternative: Use cheaper model in `.env`: `LLM_MODEL=gpt-3.5-turbo`

**Performance issues**
- Use GPU: Install CUDA-enabled PyTorch from https://pytorch.org/
- The demo uses a mock environment for testing agent logic

## Have Fun!

NetHack is one of the hardest games for AI. Don't expect to beat it quickly - the challenge is part of the fun! 🎮
