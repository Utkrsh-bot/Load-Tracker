# Load-Tracker

## Real-Time Cognitive Load Monitoring using Temporal Emotion Dynamics

Load-Tracker is a real-time cognitive load estimation system that analyzes temporal emotional patterns from webcam input to infer learner frustration, stress, and cognitive overload.

Unlike traditional frame-level emotion recognition systems, this project focuses on **emotion trajectories over time** to estimate a more stable and meaningful Cognitive Load Index (CLI).

---

# Overview

Traditional learning systems are static and unaware of a learner’s emotional or cognitive state. This often results in:

* silent frustration
* reduced engagement
* ineffective adaptation
* learning drop-offs

This project proposes a trajectory-based cognitive load estimation framework that:

1. Detects emotions in real-time
2. Tracks temporal emotion dynamics
3. Computes a Cognitive Load Index (CLI)
4. Applies smoothing and trend analysis
5. Triggers adaptive interventions when overload is detected

---

# Key Features

* Real-time facial emotion detection
* Temporal emotion trajectory modeling
* Cognitive Load Index (CLI)
* Exponential Moving Average (EMA) smoothing
* Adaptive intervention logic
* Sudden spike detection
* Sustained stress monitoring
* Baseline vs proposed method comparison
* Real-time visualization

---

# System Pipeline

```text
Webcam Input
      ↓
Emotion Detection
      ↓
Emotion Probability Sequence
      ↓
Temporal Buffer
      ↓
Feature Extraction
(Level, Trend, Variance, Happiness Drop)
      ↓
Cognitive Load Index (CLI)
      ↓
EMA Smoothing
      ↓
Adaptive Decision Logic
      ↓
Intervention / Feedback
```

---

# Core Idea

Most emotion recognition systems classify emotions frame-by-frame.

This project instead models:

```text
Emotion Dynamics Over Time
```

rather than:

```text
Single Frame Emotion Labels
```

This makes the system:

* more robust to noise
* more stable
* more interpretable
* more useful for adaptive learning systems

---

# Cognitive Load Index (CLI)

The Cognitive Load Index combines:

* current frustration intensity
* emotional trend over time
* emotional instability
* reduction in positive affect

CLI formulation:

```text
CLI = w1 * level + w2 * trend + w3 * variance + w4 * happiness_drop
```

where:

* Level → current frustration magnitude
* Trend → increasing/decreasing stress
* Variance → emotional instability
* Happiness Drop → reduction in confidence/positivity

---

# Adaptive Intervention Logic

The system performs interventions based on:

* gradual increase in cognitive load
* sustained high cognitive load
* sudden frustration spikes

Example interventions:

* Suggest hints
* Recommend easier problems
* Trigger overload alerts

---

# Technologies Used

## Languages

* Python

## Libraries

* OpenCV
* FER
* NumPy
* Matplotlib
* TensorFlow
* PyTorch

---

# Installation

## 1. Clone Repository

```bash
git clone https://github.com/Utkrsh-bot/Load-Tracker.git
cd Load-Tracker
```

---

## 2. Create Virtual Environment

### Windows (Git Bash)

```bash
python -m venv venv
source venv/Scripts/activate
```

---

## 3. Install Dependencies

```bash
pip install -r requirements.txt
```

---

## 4. Run Project

```bash
python main.py
```

---

# Example Output

```text
Emotion: angry
Level: 0.72
Trend: 0.31
Variance: 0.08
CLI: 0.48
Smoothed CLI: 0.44
State: Struggling

[ALERT] Immediate intervention
```

---

# Baseline vs Proposed Method

## Baseline

Frame-level emotional frustration:

```text
angry + sad
```

## Proposed Method

Trajectory-based CLI:

* temporal modeling
* smoothing
* adaptive logic
* cognitive state estimation

---

# Research Contributions

This project proposes:

1. Trajectory-based cognitive load estimation using temporal emotional dynamics
2. A hybrid Cognitive Load Index combining instantaneous and temporal features
3. A real-time adaptive intervention framework
4. A robust alternative to frame-level emotional classification systems

---

# Why This Project Matters

This system can be extended to:

* intelligent tutoring systems
* coding interview platforms
* online learning systems
* adaptive educational software
* mental workload estimation
* human-computer interaction systems

---

# Future Work

Potential improvements include:

* Transformer-based temporal modeling
* Multimodal fusion (keystrokes + voice + facial signals)
* Personalized cognitive load calibration
* Reinforcement learning-based intervention strategies
* Advanced facial affect models

---

# Limitations

Current limitations include:

* FER model accuracy limitations
* Lighting sensitivity
* Webcam dependency
* Limited-scale evaluation

---

# Repository Structure

```text
Load-Tracker/
│
├── main.py
├── requirements.txt
├── README.md
├── .gitignore
│
├── assets/
│   └── screenshots
│
└── sample_outputs/
```

---

# Author

Utkarsh Singh

B.Tech Information Technology
NSUT

---

# License

This project is intended
