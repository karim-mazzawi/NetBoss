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

Note: On Windows, you may need Visual Studio Build Tools for NLE.

## Try Each Agent in 1 Minute

### 1. Random Agent (Baseline)
The simplest agent - takes random actions.

```bash
python main.py --agent random --episodes 3
```

### 2. LLM-Powered Agent (Most Intelligent)
Uses GPT-4 to make smart decisions.

**Setup**: Copy `.env.example` to `.env` and add your OpenAI API key:
```bash
copy .env.example .env
# Edit .env and add: OPENAI_API_KEY=your_key_here
```

**Run**:
```bash
python main.py --agent llm --episodes 3
```

### 3. Hybrid Agent (Rule-Based + Neural)
Combines hand-crafted rules with neural networks.

```bash
python main.py --agent hybrid --episodes 3
```

### 4. Deep RL Agent (Learnable)
A DQN agent that learns through reinforcement learning.

**Train it first**:
```bash
python train.py --agent rl --episodes 100
```

**Then run it**:
```bash
python main.py --agent rl --checkpoint checkpoints/rl_best.pth --episodes 3
```

## Render the Game

See what's happening in the terminal:

```bash
python main.py --agent llm --episodes 1 --render
```

## Monitor Training

When training RL agents, you can visualize progress with TensorBoard:

```bash
# In one terminal, start training
python train.py --agent rl --episodes 1000

# In another terminal, start TensorBoard
tensorboard --logdir=logs
```

Then open http://localhost:6006 in your browser.

## Evaluate Performance

Run a proper evaluation over many episodes:

```bash
python evaluate.py --agent rl --checkpoint checkpoints/rl_best.pth --episodes 100
```

Results are saved to `results/` directory.

## Next Steps

- **Customize agents**: Edit files in `agents/` directory
- **Try different characters**: Use `--character` flag (e.g., "wiz-elf-cha-mal")
- **Extend the framework**: Add your own agent by inheriting from `BaseAgent`
- **Read the full README**: Check `README.md` for detailed documentation

## Common Issues

**ImportError: No module named 'nle'**
- Solution: `pip install nle`
- On Windows, may need: https://visualstudio.microsoft.com/downloads/ (Build Tools)

**LLM agent not working**
- Check `.env` file has valid `OPENAI_API_KEY`
- Alternative: Use cheaper model in `.env`: `LLM_MODEL=gpt-3.5-turbo`

**Training is slow**
- Use GPU: Install CUDA-enabled PyTorch from https://pytorch.org/
- Reduce episodes or use smaller network

## Have Fun!

NetHack is one of the hardest games for AI. Don't expect to beat it quickly - the challenge is part of the fun! 🎮
