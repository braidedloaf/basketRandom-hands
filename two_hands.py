# Two-hand vertical threshold -> independent key holds (Windows/PyCharm)
# - Each detected hand controls its own key while above THRESH (y_norm < THRESH).
# - Releases when below or when hand disappears.
# - Uses anatomical handedness if available, otherwise assigns by screen x-position.

import cv2, numpy as np, atexit
from pynput import keyboard as kb
import mediapipe as mp

# ===== CONFIG =====
CAM_INDEX = 0                 # 0 = default camera
THRESH = 0.50                 # 0..1 (0=top). Hold while y_norm < THRESH
SMOOTHING_ALPHA = 0.25        # EMA smoothing for stability
DRAW = True                   # Show camera window

# Map keys for each hand
HAND_KEYS = {
    "Left": kb.Key.up,      # left hand holds Left Arrow
    "Right": 'ww',    # right hand holds Right Arrow
}

# Optional: key held only when BOTH hands are above threshold (None = disable)
BOTH_HANDS_KEY = None  # e.g. kb.Key.up

# ===== SETUP =====
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    model_complexity=0, max_num_hands=2,
    min_detection_confidence=0.5, min_tracking_confidence=0.5
)

cap = cv2.VideoCapture(CAM_INDEX, cv2.CAP_DSHOW)  # CAP_DSHOW is best for Windows

kbd = kb.Controller()
ema_y = {"Left": None, "Right": None}
held = {"Left": False, "Right": False}
held_both = False

def exp_smooth(prev, x, a):
    return x if prev is None else (a*x + (1-a)*prev)

def press_key(key):
    try: kbd.press(key)
    except: pass

def release_key(key):
    try: kbd.release(key)
    except: pass

def press_if_needed(lbl):
    key = HAND_KEYS.get(lbl)
    if key and not held[lbl]:
        press_key(key); held[lbl] = True

def release_if_needed(lbl):
    key = HAND_KEYS.get(lbl)
    if key and held[lbl]:
        release_key(key); held[lbl] = False

def press_both():
    global held_both
    if BOTH_HANDS_KEY and not held_both:
        press_key(BOTH_HANDS_KEY); held_both = True

def release_both():
    global held_both
    if BOTH_HANDS_KEY and held_both:
        release_key(BOTH_HANDS_KEY); held_both = False

def cleanup():
    for lbl in ("Left","Right"): release_if_needed(lbl)
    release_both()
    cap.release(); cv2.destroyAllWindows(); hands.close()

atexit.register(cleanup)

# ===== MAIN LOOP =====
while True:
    ok, frame = cap.read()
    if not ok: break
    frame = cv2.flip(frame, 1)
    h, w = frame.shape[:2]
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    res = hands.process(rgb)

    seen = {"Left": False, "Right": False}
    pairs = []

    if res.multi_hand_landmarks:
        lms = res.multi_hand_landmarks
        hds = getattr(res, "multi_handedness", None)

        for idx, lm in enumerate(lms):
            label = None
            if hds and len(hds) > idx and hds[idx].classification:
                label = hds[idx].classification[0].label  # 'Left'/'Right'

            ys = np.array([p.y for p in lm.landmark], dtype=np.float32)
            xs = np.array([p.x for p in lm.landmark], dtype=np.float32)
            y_min, y_max = ys.min(), ys.max()
            x_min, x_max = xs.min(), xs.max()
            cx = float(0.5*(x_min + x_max))
            cy = float(0.5*(y_min + y_max))
            pairs.append({"lm": lm, "cx": cx, "cy": cy,
                          "x_min": x_min, "x_max": x_max,
                          "y_min": y_min, "y_max": y_max,
                          "label": label})

        # Assign labels if missing
        unlabeled = [p for p in pairs if p["label"] not in ("Left","Right")]
        if unlabeled:
            if len(pairs) == 2:
                s = sorted(pairs, key=lambda p: p["cx"])
                s[0]["label"], s[1]["label"] = "Left", "Right"
            else:
                p = unlabeled[0]
                p["label"] = "Left" if p["cx"] < 0.5 else "Right"

        # Process per hand
        for p in pairs:
            lbl = p["label"]
            if lbl not in ("Left","Right"): continue
            seen[lbl] = True
            ema_y[lbl] = exp_smooth(ema_y[lbl], p["cy"], SMOOTHING_ALPHA)

            if ema_y[lbl] < THRESH: press_if_needed(lbl)
            else: release_if_needed(lbl)

            if DRAW:
                pt1 = (int(p["x_min"]*w), int(p["y_min"]*h))
                pt2 = (int(p["x_max"]*w), int(p["y_max"]*h))
                color = (0,255,0) if lbl=="Left" else (0,128,255)
                cv2.rectangle(frame, pt1, pt2, color, 2)
                cv2.circle(frame, (int(0.5*(p["x_min"]+p["x_max"])*w),
                                   int(ema_y[lbl]*h)), 6, (0,255,255), -1)
                cv2.putText(frame, f"{lbl}: y={ema_y[lbl]:.3f} {'HOLD' if held[lbl] else 'rel'}",
                            (pt1[0], max(15, pt1[1]-6)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255,255,255), 2)

    # Release unseen
    for lbl in ("Left","Right"):
        if not seen[lbl]: release_if_needed(lbl)

    # Both-hands logic
    if BOTH_HANDS_KEY:
        if all(seen.values()) and all(ema_y[l] is not None and ema_y[l] < THRESH for l in ("Left","Right")):
            press_both()
        else:
            release_both()

    if DRAW:
        mid = int(THRESH*h)
        cv2.line(frame, (0, mid), (w, mid), (255,255,255), 1)
        cv2.imshow("Two-hand control", frame)

    if cv2.waitKey(1) & 0xFF == 27:  # ESC
        break

cleanup()
