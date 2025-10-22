import subprocess
import sys

def install_requirements():
    """Ensure dependencies are installed."""
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"])

def start_script():
    """Run the two_hands.py script."""
    subprocess.run([sys.executable, "two_hands.py"])

if __name__ == "__main__":
    install_requirements()
    start_script()