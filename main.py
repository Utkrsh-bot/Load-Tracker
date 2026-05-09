from collections import deque
from fer import FER
import cv2
import numpy as np
import matplotlib.pyplot as plt

# =========================
# STORAGE
# =========================
emotion_history = deque(maxlen=20)
cli_values = []
baseline_values = []

# =========================
# FUNCTIONS
# =========================
def compute_features(history):
    if len(history) < 5:
        return None

    angry = [h['angry'] for h in history]
    sad = [h['sad'] for h in history]
    happy = [h['happy'] for h in history]
    fear = [h['fear'] for h in history]

    frustration = np.array(angry) + np.array(sad) + 0.5*np.array(fear)

    # NEW: magnitude
    level = 1.2*frustration[-1] 

    trend = frustration[-1] - frustration[0]
    variance = np.var(frustration)
    happiness_drop = happy[0] - happy[-1]
    # current_frustration = emotions['angry'] + emotions['sad']

    # if current_frustration > 0.75:
    #     print(" Immediate intervention (high frustration)")

    return level, trend, variance, happiness_drop


def compute_cli(level, trend, variance, drop):
    return (
        0.6 * level +        # 🔥 NEW (MOST IMPORTANT)
        0.3 * trend +
        0.2 * variance +
        0.1 * drop
    )


def interpret_cli(cli):
    if cli < 0.15:
        return "Relaxed"
    elif cli < 0.3:
        return "Focused"
    elif cli < 0.45:
        return "Struggling"
    else:
        return "Overloaded"


def adaptive_action(state):
    if state == "Struggling":
        print(" Suggestion: Take a hint")
    elif state == "Overloaded":
        print(" Suggestion: Switch to easier problem")


# =========================
# INIT
# =========================
detector = FER(mtcnn=True)
cap = cv2.VideoCapture(0)

ema_cli = 0
alpha = 0.7
prev_cli = 0
high_cli_count = 0

print("Press ESC to exit")

# =========================
# MAIN LOOP
# =========================
while True:
    ret, frame = cap.read()
    delta = ema_cli - prev_cli
    prev_cli = ema_cli
    if not ret:
        break

    try:
        result = detector.detect_emotions(frame)
    except Exception as e:
        print("Detection error, skipping frame")
        continue

    if result:
        emotions = result[0]["emotions"]
        emotion_history.append(emotions)

        dominant = max(emotions, key=emotions.get)
        print("\nEmotion:", dominant, emotions)

        # -------------------------
        # BASELINE (raw emotion)
        # -------------------------
        baseline = emotions['angry'] + emotions['sad']
        baseline_values.append(baseline)
        current_frustration = emotions['angry'] + emotions['sad']

        if current_frustration > 0.75:
            print(" Immediate intervention (high frustration)")

        # -------------------------
        # FEATURES + CLI
        # -------------------------
        features = compute_features(emotion_history)

        if features:
            level, trend, variance, drop = features
            cli = compute_cli(level, trend, variance, drop)

            # -------------------------
            # CONFIDENCE WEIGHTING
            # -------------------------
            confidence = max(emotions.values())
            cli = confidence * cli

            # -------------------------
            # EMA SMOOTHING
            # -------------------------
            new_ema = alpha * cli + (1 - alpha) * ema_cli
            delta = new_ema - ema_cli
            ema_cli = new_ema

            cli_values.append(ema_cli)

            # -------------------------
            # INTERPRETATION
            # -------------------------
            state = interpret_cli(ema_cli)

            print(f"Level: {level:.3f}, Trend: {trend:.3f}, Var: {variance:.3f}, Drop: {drop:.3f}")
            print(f"CLI: {cli:.3f} | Smoothed CLI: {ema_cli:.3f}")
            print("State:", state)

            # -------------------------
            # ADAPTIVE ACTION
            # -------------------------
            # adaptive_action(state)
            if ema_cli > 0.25 and delta > 0.03:
                print("Suggest hint (increasing struggle)")

            if ema_cli > 0.35:
                high_cli_count += 1
            else:
                high_cli_count = 0

            if high_cli_count > 10:
                print(" Strong intervention needed")

            if delta > 0.15:
                print(" Sudden frustration detected")

            # -------------------------
            # DISPLAY ON SCREEN
            # -------------------------
            cv2.putText(frame, f"{state}", (20, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 1,
                        (0, 255, 0), 2)
            
    if not result:
        cv2.imshow("Cognitive Load Monitor", frame)
        if cv2.waitKey(1) == 27:
            break
        continue

    cv2.imshow("Cognitive Load Monitor", frame)

    if cv2.waitKey(1) == 27:
        break

# =========================
# CLEANUP
# =========================
cap.release()
cv2.destroyAllWindows()

# =========================
# PLOTTING
# =========================
plt.figure()
plt.plot(baseline_values, label="Raw Emotion (Baseline)")
plt.plot(cli_values, label="CLI (Proposed)", linewidth=2)
plt.legend()
plt.title("Baseline vs Cognitive Load Index")
plt.xlabel("Time")
plt.ylabel("Value")
plt.show()