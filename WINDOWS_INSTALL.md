# NetBoss Installation Guide for Windows

## The NLE Challenge on Windows

NLE (NetHack Learning Environment) requires compilation and build tools on Windows. Here's how to install it:

### Option 1: Install Visual Studio Build Tools (Recommended)

1. **Download Visual Studio Build Tools**:
   - Go to: https://visualstudio.microsoft.com/downloads/
   - Scroll down to "Tools for Visual Studio"
   - Download "Build Tools for Visual Studio 2022"

2. **Install C++ Build Tools**:
   - Run the installer
   - Select "Desktop development with C++"
   - Click Install (this will take 5-10 minutes)

3. **Restart your PowerShell/Terminal**

4. **Install NLE**:
```powershell
pip install nle
```

### Option 2: Use Pre-built Wheels (Easier but may not be latest version)

Check if there's a pre-built wheel available:
```powershell
pip install nle --find-links https://github.com/facebookresearch/nle/releases
```

### Option 3: Use WSL (Windows Subsystem for Linux)

If you have WSL installed:
```bash
# In WSL terminal
pip install nle
```

### Option 4: Use Docker

Create a Docker container with everything pre-installed:
```powershell
docker pull python:3.11
docker run -it -v f:\projects\NetBoss:/app python:3.11 bash
cd /app
pip install -r requirements.txt
python main.py --agent random --episodes 3
```

## Quick Test Without NLE

While you install NLE, you can test the agent logic with our demo mode:

```powershell
python demo.py --agent random
```

This runs a simplified environment without requiring NLE.

## Verify Installation

Once NLE is installed, test it:

```powershell
python -c "import nle; print('NLE installed successfully!')"
```

Then run NetBoss:

```powershell
python main.py --agent random --episodes 3
```

## Common Errors

### "error: Microsoft Visual C++ 14.0 or greater is required"
- **Solution**: Install Visual Studio Build Tools (Option 1 above)

### "fatal: not a git repository"
- **Solution**: This is just a warning, ignore it

### "ModuleNotFoundError: No module named 'nle'"
- **Solution**: NLE not installed yet, follow one of the options above

### Everything else works but NLE won't install
- **Temporary Solution**: Use demo.py to test agent logic
- **Or**: Use the LLM agent which works without NLE for logic testing

## Need Help?

- NLE GitHub: https://github.com/facebookresearch/nle
- NLE Issues: https://github.com/facebookresearch/nle/issues
- NetBoss is ready, just waiting for NLE!

