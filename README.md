# Smart Gym Assistant — AI Workout Tracker Using Computer Vision

**Academic Project:** Computer Engineering — Visual Tracking & Intelligent Applications (2026-2027)  
**Authors:** Loua Ben Afia & Abir Rouag  
**Supervisor:** Dr. Rihab Laajili, Polytechnic Institute  

---

> 📘 **New here?** Read the interactive guide [docs/HOW_IT_WORKS.md](docs/HOW_IT_WORKS.md): models and why we chose them, every module and function, and step-by-step simulations you can re-run with `python -m scripts.simulate`.

## 1. Overview & Biomechanical Philosophy

The **Smart Gym Assistant** is a camera-agnostic, edge-first Computer Vision system that transforms standard video footage (smartphones, recorded MP4/AVI/MOV files, or a live browser camera) into structured biomechanical feedback.

### Problems Solved in Solo Resistance Training
1. **Lost Counts:** Losing track of repetitions mid-set due to physical fatigue.
2. **Form Degradation:** Subtle postural breakdowns (knee collapse, trunk lean, shoulder swing) go unnoticed without real-time feedback.
3. **Inconsistency:** Lack of objective, quantified range of motion and velocity metrics over time.
4. **Commercial Opaque "Black-Box" Solutions:** Relying on proprietary hardware, subscriptions, or uninterpretable neural network outputs.

### Engineering Philosophy
This system is built upon **explainability and mathematical transparency**:
- **5 Decoupled Modules:** Video I/O → Pose Estimation → Temporal Tracking → Exercise Analysis → Dashboard.
- **Deterministic Finite State Machines (FSM):** Repetitions are strictly validated only when the user passes through every biomechanical state in order. Reversals or partial depth attempts are **cleanly rejected** (`rejected_attempts + 1`) and diagnosed with human-readable coaching cues.
- **Pure Vector Geometry:** Angles (knee, hip, ankle, elbow, trunk inclination) are calculated via Euclidean vector trigonometry with aspect-ratio correction and automatic body-side visibility selection.
- **No Streamlit Dependency in `core/`:** The entire tracking engine operates as an independent Python library with zero UI dependencies.

---

## 2. System Architecture

```mermaid
flowchart LR
    subgraph M1["Module 1: Video I/O"]
        V["File / Webcam Source"]
    end

    subgraph M2["Module 2: Pose"]
        MP["MediaPipe Pose (0.10.21)\n12 Core Landmarks"]
    end

    subgraph M3["Module 3: Tracking"]
        TR["Temporal Tracker\n(EMA + Occlusion Hold)"]
    end

    subgraph M4["Module 4: Analysis"]
        FSM["Biomechanical FSM\n(Squat / Curl Engine)"]
        FB["Feedback Rules"]
    end

    subgraph M5["Module 5: Dashboard & Coaching"]
        UI["Streamlit 2-Section App\n(Exercise Analysis + Fitness Plan)"]
    end

    V -->|"(frame_idx, t, bgr_image)"| MP
    MP -->|"PoseFrame"| TR
    TR -->|"Tracked Pose"| FSM
    FSM -->|"FrameResult + RepEvents"| UI
    FB -.->|"Coaching Messages"| UI
```

---

## 3. Finite State Machines (FSM)

### 3.1 Squat FSM (4 States)
```mermaid
stateDiagram-v2
    [*] --> STANDING
    STANDING --> DESCENDING: Knee < 150°
    DESCENDING --> BOTTOM: Knee <= 100° (Valid Depth)
    DESCENDING --> STANDING: Knee > 150° without BOTTOM [REJECTED: insufficient_depth]
    BOTTOM --> ASCENDING: Knee > 110° (Hysteresis +10°)
    ASCENDING --> STANDING: Knee >= 160° [REP COUNT + 1]
    ASCENDING --> DESCENDING: Knee drops prematurely [REJECTED: incomplete_extension]
```
- **Monitored Variables:** Knee flexion, Hip angle, Ankle angle, Trunk inclination.
- **Biomechanical Guardrails:**
  - `insufficient_depth`: "Go lower — squat depth not reached" (reversed before knee $\le 100^\circ$).
  - `excessive_trunk_lean`: "Keep your chest up — reduce forward lean" (trunk $> 45^\circ$).
  - `incomplete_extension`: "Stand up fully" (failed to return to $\ge 160^\circ$).

### 3.2 Bicep Curl FSM (4 States)
```mermaid
stateDiagram-v2
    [*] --> EXTENDED
    EXTENDED --> CURLING: Elbow < 140°
    CURLING --> FLEXED: Elbow <= 50° (Peak Flexion)
    CURLING --> EXTENDED: Elbow > 140° without FLEXED [REJECTED: incomplete_flexion]
    FLEXED --> LOWERING: Elbow > 60° (Hysteresis +10°)
    LOWERING --> EXTENDED: Elbow >= 150° [REP COUNT + 1]
```
- **Monitored Variables:** Elbow flexion, Shoulder displacement drift.
- **Biomechanical Guardrails:**
  - `incomplete_flexion`: "Curl higher — complete peak contraction" (never reached $\le 50^\circ$).
  - `shoulder_compensation`: "Keep your shoulder still — avoid swinging" (shoulder drifted $> 0.08 \times \text{torso length}$).

---

## 4. Installation & Quickstart

### Prerequisites
- Python 3.10, 3.11 or 3.12 (`mediapipe==0.10.21` has no wheels for Python 3.13+; the older `0.10.14` pin is no longer on PyPI)
- Modern laptop or desktop CPU (no GPU required; runs at $\ge 20$ FPS on modern processors)

### Step 1: Clone and Create Virtual Environment
```bash
git clone https://github.com/Louua/Smart-Gym-Assistant.git
cd Smart-Gym-Assistant
python -m venv .venv

# On Windows:
.\.venv\Scripts\activate

# On Linux/macOS:
source .venv/bin/activate
```

### Step 2: Install Dependencies
```bash
pip install -r requirements.txt
```

### Step 3: Run the Dashboard
```bash
streamlit run app/Home.py
```
Open your browser at `http://localhost:8501`.

The app is organized into **three sections**:
1. **Exercise Analysis (`app/pages/1_Exercise_Analysis.py`):** Upload an exercise image (`.png`, `.jpg`) or workout video (`.mp4`, `.avi`, `.mov`), or use a sample video, for pose detection, biomechanical explanations, coaching solutions, and Plotly analytics.
1. **Live Workout Coach (`app/pages/3_Live_Workout.py`):** Train in front of your camera for **real-time** rep counting, form cues, a live angle chart and a rep target, then get the full session report when you press Stop. The browser camera works on `localhost`; other devices need the app served over HTTPS.
2. **Personalized Fitness Recommendations (`app/pages/2_Fitness_Recommendations.py`):** Enter your weight, height, gender, fitness goal (*Improving Fitness*, *Building Strength*, *Increasing Endurance*, *Staying Active*), experience level, and joint-friendly preferences to generate a safety-first weekly plan (exportable as Markdown or JSON).

---

## 5. Running on Kaggle

The project is adapted to run headlessly in **Kaggle Notebooks** (including GPU/CPU instances and Python 3.12+ environments via a `uv` Python 3.11 venv):

### Option A: Import Ready-Made Kaggle Notebook
1. Open [kaggle.com/code](https://www.kaggle.com/code) -> **New Notebook** -> **File** -> **Import Notebook**.
2. Upload `smartgymia.ipynb` (or `kaggle/smart_gym_kaggle.ipynb`).
3. Turn **Internet: On** in Notebook Settings and run the cells to clone the repo, set up Python 3.11 (`mediapipe==0.10.21`, `protobuf>=4.25.3,<5`), run batch video analysis, convert outputs to H.264, and optionally launch the Streamlit UI via Cloudflare Tunnel.

### Option B: Headless Batch Processing CLI
```bash
python run_kaggle.py \
  --video data/videos/squat_sample.mp4 \
  --exercise Squats \
  --out_video output_annotated.mp4 \
  --out_json session.json \
  --out_csv reps.csv
```

### Option C: Launch Streamlit Web UI on Kaggle via Cloudflare Tunnel
In a Kaggle notebook cell (with `MPLBACKEND=Agg` set for headless environments):
```python
import os, subprocess, time

env = os.environ.copy()
env["MPLBACKEND"] = "Agg"

# 1. Start Streamlit headless in background
subprocess.Popen(
    ["/kaggle/working/py311/bin/streamlit", "run", "app/Home.py", "--server.port=8501", "--server.headless=true"],
    env=env,
)
time.sleep(4)

# 2. Open public Cloudflare tunnel
if not os.path.exists("cloudflared"):
    !wget -q -nc https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64 -O cloudflared
    !chmod +x cloudflared

!./cloudflared tunnel --url http://localhost:8501
```

---

## 6. Running Tests

Unit tests cover vector trigonometry, coordinate EMA smoothing, occlusion carry-forward, squat FSM, curl FSM, feedback translation, single-image analysis, and personalized fitness recommendations:
```bash
pytest -q
```

---

## 7. How to Add a New Exercise

The architecture is designed for seamless extensibility. Adding a new exercise requires writing **one new class** without modifying existing modules:

1. Create `core/exercises/new_exercise.py`:
   ```python
   from core.exercises.base import Exercise
   from core.models import PoseFrame, FrameResult, RepEvent

   class OverheadPressExercise(Exercise):
       def __init__(self, config=None):
           super().__init__(name="Overhead Press", config=config)
           self.current_state = "RACK"

       def update(self, frame: PoseFrame, image_width: int, image_height: int, side_override="auto") -> FrameResult:
           # 1. Calculate joint angles using core.geometry
           # 2. Advance FSM states
           # 3. Return FrameResult
           pass

       def reset(self):
           super().reset()
           self.current_state = "RACK"
   ```
2. Register the class in `core/exercises/__init__.py`:
   ```python
   EXERCISE_REGISTRY["Overhead Press"] = OverheadPressExercise
   ```
3. Add threshold defaults in `config/thresholds.yaml`.

---

## 8. Benchmark Evaluation Framework

To evaluate accuracy against annotated test footage:
```bash
# Generate synthetic demo test video (UI smoke test only — MediaPipe does not detect the
# stick figure as a person, so these always report 0 reps; use real recordings for accuracy)
python -m scripts.generate_demo_video --exercise squat --out data/videos/demo_squat.mp4
python -m scripts.generate_demo_video --exercise curl --out data/videos/demo_curl.mp4

# Run evaluation CLI
python -m evaluation.evaluate --gt evaluation/ground_truth_template.csv --videos data/videos --out evaluation/report.csv
```
This generates:
- `evaluation/report.csv`: Complete metrics per video.
- `evaluation/report.md`: Benchmark report with Repetition Count MAE, Latency, and Visibility grouped by lighting, angle, and occlusion.

---

## 9. Tech Stack

- **Computer Vision:** OpenCV (`opencv-python`), MediaPipe Pose (`mediapipe==0.10.21`)
- **Signal Processing & Maths:** NumPy, SciPy (`scipy.signal`)
- **Web UI:** Streamlit (`app/Home.py`)
- **Visual Analytics:** Plotly Graph Objects
- **Configuration & Quality:** PyYAML, pytest
