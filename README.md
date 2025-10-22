- Uses **MediaPipe Hands** for detection and handedness classification.
- Maps each hand to its own keyboard key.
- Optionally defines an additional key that is pressed only when both hands are raised above the threshold.
- Includes exponential smoothing to reduce jitter.
- Real-time camera display with visual feedback.

---

## Installation

1. Make sure Python 3.9+ is installed.
2. Clone or copy this repository or download as .zip. 
3. Install dependencies or run `start.py`:

   ```bash
   pip install -r requirements.txt
