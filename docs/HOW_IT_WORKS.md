# How Smart Gym Assistant Works

> An interactive walkthrough of the app: what it does, which models it uses and why, how every module and function works, and step-by-step simulations produced by the real code.

**How to read this document**

- Sections marked ▶ are collapsible: click them to open the details, code, and quiz answers.
- Diagrams are drawn with Mermaid and render directly on GitHub.
- **Every number in the simulation tables was produced by running the project's own code** with [`scripts/simulate.py`](../scripts/simulate.py). You can re-run them and change the parameters yourself (see [§10 Try it yourself](#10-try-it-yourself)).

## Contents

1. [What the app does](#1-what-the-app-does)
2. [Architecture at a glance](#2-architecture-at-a-glance)
3. [The models we use and why we chose them](#3-the-models-we-use-and-why-we-chose-them)
4. [Module 1: Video input](#4-module-1-video-input)
5. [Module 2: Pose estimation](#5-module-2-pose-estimation)
6. [Module 3: Temporal tracking and geometry](#6-module-3-temporal-tracking-and-geometry)
7. [Module 4: Exercise analysis (state machines, feedback, scores)](#7-module-4-exercise-analysis)
8. [Single-image analysis](#8-single-image-analysis)
9. [Personalized fitness recommendations](#9-personalized-fitness-recommendations)
10. [Try it yourself](#10-try-it-yourself)
11. [Results on real videos](#11-results-on-real-videos)
12. [Dashboard, CLI and evaluation tools](#12-dashboard-cli-and-evaluation-tools) (incl. [12.1 Live Workout Coach](#121-live-workout-coach))
13. [Configuration reference](#13-configuration-reference)
14. [Limitations](#14-limitations)
15. [Function reference](#15-function-reference)
16. [Glossary and credits](#16-glossary-and-credits)

---

## 1. What the app does

Smart Gym Assistant is a **computer-vision workout coach** that runs on an ordinary laptop CPU. It has three parts:

| Section | Input | Output |
|---|---|---|
| **🔬 Exercise Analysis** | A photo or a video file of someone doing **squats** or **bicep curls** | A skeleton overlay with joint angles, a **repetition count**, **rejected attempts** with the reason, live coaching cues, 0–100 form scores, charts, and CSV/JSON export |
| **📹 Live Workout Coach** | Your **camera, live in the browser**, while you train | The same analysis in real time: skeleton overlay, rep counter with a target, instant form cues, a live angle chart, then the full report when you press Stop ([§12.1](#121-live-workout-coach)) |
| **🧭 Fitness Recommendations** | Weight, height, gender, goal, experience level, equipment, schedule, joint-friendly options | A weekly, safety-first exercise plan, exportable as Markdown or JSON |

The core design choice is **explainability**: a neural network only finds the body joints. Everything after that (angles, rep counting, form errors, scores, recommendations) is **plain geometry and explicit rules**, so every decision can be traced back to a number and a threshold.

---

## 2. Architecture at a glance

The engine (`core/`) is a plain Python library with no dependency on the user interface, so it is shared by the Streamlit app, the headless CLI, the evaluation harness and the unit tests.

```mermaid
flowchart LR
    subgraph M1["① Video input<br/>core/video_input.py"]
        V["File / webcam<br/>(frame_idx, t, BGR image)"]
    end
    subgraph M2["② Pose estimation<br/>core/pose_estimator.py"]
        P["MediaPipe Pose<br/>33 → 12 landmarks"]
    end
    subgraph M3["③ Tracking + geometry<br/>core/tracker.py, core/geometry.py"]
        T["EMA smoothing<br/>occlusion hold"]
        G["joint angles<br/>side selection"]
    end
    subgraph M4["④ Exercise analysis<br/>core/exercises/, core/feedback.py"]
        F["Squat / Curl<br/>state machines"]
        R["Feedback rules"]
    end
    subgraph M5["⑤ Presentation<br/>app/, run_kaggle.py"]
        UI["Streamlit dashboard<br/>CLI · CSV · JSON"]
    end
    V --> P --> T --> G --> F --> UI
    F --> R --> UI
    S["core/pipeline.py<br/>WorkoutPipeline<br/>(orchestrates ①–④, computes scores)"] -.-> M1 & M2 & M3 & M4
```

### What happens to one video frame

```mermaid
sequenceDiagram
    autonumber
    participant Src as VideoSource
    participant Pose as PoseEstimator
    participant Trk as TemporalTracker
    participant Ex as Exercise (FSM)
    participant UI as Dashboard
    Src->>Pose: (frame_idx, t, BGR image)
    Pose->>Pose: BGR→RGB, run MediaPipe
    Pose->>Trk: PoseFrame (12 keypoints with x, y, visibility) or None
    Trk->>Trk: EMA-smooth visible joints, hold occluded ones
    Trk->>Ex: smoothed PoseFrame
    Ex->>Ex: pick body side, compute angles, check form rules
    Ex->>Ex: advance the state machine, record reps
    Ex->>UI: FrameResult (angles, state, rep count, feedback)
    Pose->>UI: annotated frame (skeleton + HUD)
```

The data passed between modules is defined in [`core/models.py`](../core/models.py):

| Data class | Meaning | Key fields |
|---|---|---|
| `Keypoint` | One joint | `x`, `y` normalized to [0, 1], `visibility` in [0, 1] |
| `PoseFrame` | All joints in one frame | `frame_idx`, `timestamp_s`, `keypoints` (dict, or `None` if nobody was detected) |
| `FrameResult` | The analysis of one frame | `angles`, FSM `state`, `rep_count`, `active_feedback`, `mean_visibility` |
| `RepEvent` | One repetition attempt | `start_s`, `end_s`, `min_angle`, `max_angle`, `valid`, `issues` |
| `SessionResult` | A whole workout | `frames`, `reps`, `rejected_attempts`, `summary` (scores, latency) |

---

## 3. The models we use and why we chose them

### 3.1 The only machine-learning model: MediaPipe Pose (BlazePose)

| Property | Value in this project |
|---|---|
| Library | Google MediaPipe, `mediapipe==0.10.21`, legacy `mp.solutions.pose` API |
| Underlying model | **BlazePose GHUM**, a lightweight convolutional network designed for phones and CPUs |
| Model size used | `model_complexity=1` ("Full"; 0 = Lite, 2 = Heavy) |
| Output | 33 body landmarks, each with x, y, z and a **visibility** score |
| Landmarks we keep | 12: shoulders, elbows, wrists, hips, knees and ankles (left and right) |
| Mode | Video mode (tracking between frames) for videos; `static_image_mode=True` for photos |
| Measured speed | About 53–67 FPS end-to-end on a laptop CPU in our tests (no GPU) |

<details>
<summary>▶ How BlazePose finds a body: detector + tracker</summary>

BlazePose works in two stages:

1. **Detector.** A fast detector finds the person and computes a region of interest (ROI) around the body.
2. **Landmark model.** A second network looks only inside the ROI and predicts the 33 landmarks, plus a visibility score for each (how likely the joint is visible rather than hidden or out of frame).

In **video mode**, the detector does not run on every frame. The landmarks from the previous frame are used to predict the next ROI ("tracking"), and the detector only runs again when tracking is lost. This is why video mode is much faster than running a detector on each frame, and why our pipeline keeps one `PoseEstimator` open for the whole video.

`min_detection_confidence` and `min_tracking_confidence` (both 0.5, from `config/thresholds.yaml`) control when a detection is accepted and when the tracker gives up and re-detects.

</details>

<details>
<summary>▶ The 12 landmarks we keep (and their MediaPipe indices)</summary>

| Joint | Left index | Right index | Used for |
|---|---|---|---|
| Shoulder | 11 | 12 | trunk inclination, elbow angle, hip angle, shoulder drift |
| Elbow | 13 | 14 | elbow angle (curls) |
| Wrist | 15 | 16 | elbow angle (curls) |
| Hip | 23 | 24 | knee angle, hip angle, trunk inclination |
| Knee | 25 | 26 | knee angle (squats) |
| Ankle | 27 | 28 | knee angle, ankle angle |

The mapping lives in `LANDMARK_MAP` in [`core/pose_estimator.py`](../core/pose_estimator.py). Face, hand and foot landmarks are dropped because neither exercise needs them.

</details>

### 3.2 Why MediaPipe and not another pose model?

| Candidate | Strengths | Why we did not choose it |
|---|---|---|
| **MediaPipe Pose (chosen)** | Real-time on CPU; `pip install` with no extra setup; per-joint **visibility** score; video tracking mode; free Apache-2.0 license | Detects only **one person**, so it is not suited for crowded gyms |
| OpenPose | Classic multi-person, bottom-up method; many keypoints | Heavy; practically needs a GPU; more complex to install |
| MoveNet (Lightning / Thunder) | Very fast; 17 COCO keypoints | Distributed for TensorFlow / TF Lite, so it needs more integration work; MediaPipe gave us a ready-made Python API with video tracking and per-joint visibility |
| YOLO-pose (Ultralytics) | Multi-person; accurate | Larger models, ideally a GPU; AGPL-3.0 license |
| HRNet / MMPose | State-of-the-art accuracy | Heavy research frameworks; slow on CPU |

The deciding factors were **running on a normal laptop CPU** (the project's "edge-first" goal), the **visibility score** (we use it for side selection, occlusion handling and low-visibility warnings), and **easy installation** for students and graders.

### 3.3 Why rules instead of a second neural network?

We could have trained a classifier to count reps or grade form. We deliberately did not:

| Rule-based approach (chosen) | Learned classifier (rejected) |
|---|---|
| Needs **no labelled training data** | Needs many labelled videos per exercise |
| Every decision is explainable ("knee never went below 100°") | Hard to explain why a rep was rejected |
| Thresholds can be changed in a YAML file | Changing behaviour means retraining |
| Adding an exercise = writing one class | Adding an exercise = collecting a new dataset |
| Behaves predictably and is unit-testable | Can fail silently on unusual inputs |

So the "models" after pose estimation are **mathematical models**: vector geometry for angles, an **exponential moving average (EMA)** for smoothing, and **finite state machines (FSMs)** for repetitions.

---

## 4. Module 1: Video input

**File:** [`core/video_input.py`](../core/video_input.py)

All sources share one interface, `VideoSource`, so the pipeline does not care whether frames come from a file or a camera.

| Class / method | What it does |
|---|---|
| `VideoSource.frames()` | Generator yielding `(frame_idx, timestamp_s, bgr_image)` |
| `.fps`, `.dimensions`, `.frame_count` | Frame rate (falls back to 30 if unknown), `(width, height)` after resizing, total frames (−1 for a live stream) |
| `FileVideoSource(path, max_width=960)` | Reads MP4/AVI/MOV with OpenCV. Wide videos are **downscaled to 960 px** (keeping the aspect ratio) to keep inference fast. Timestamps are `frame_idx / fps`, so they are exact. |
| `WebcamVideoSource(device_index)` | Reads a camera attached to the machine running Python (used by scripts; the dashboard uses the browser camera instead, see [§12.1](#121-live-workout-coach)). Timestamps come from a real clock, because webcam frame rates vary. |
| `LiveFrameSource` ([`core/live.py`](../core/live.py)) | Metadata-only source for the browser camera: frames are *pushed* into the pipeline one at a time instead of being read in a loop. |
| `release()` / context manager | Always frees the file or camera handle |
| `VideoOpenError` | Raised when the file or camera cannot be opened, so the UI can show a clear error |

---

## 5. Module 2: Pose estimation

**File:** [`core/pose_estimator.py`](../core/pose_estimator.py)

| Function | What it does |
|---|---|
| `PoseEstimator(model_complexity, min_detection_confidence, min_tracking_confidence, static_image_mode)` | Creates one MediaPipe Pose instance |
| `process_frame(bgr, idx, t)` | Converts BGR→RGB (MediaPipe expects RGB), runs inference, and returns a `PoseFrame` with the 12 keypoints, or `keypoints=None` if no person is found |
| `draw_skeleton(...)` | Draws limbs, joints and the HUD: state, rep count, angle readout and warnings. The **tracked side is green**, the other side is grey/orange. |
| `_ascii(text)` | Converts text for OpenCV's ASCII-only fonts (`°` → `deg`, `—` → `-`); without it these characters are drawn as `??` |
| `close()` / context manager | Releases the MediaPipe graph |

Example output on a real photo (public-domain image, see [credits](#16-glossary-and-credits)): the green limbs are the side the app measured.

![Single-image analysis with skeleton and angle readout](images/image_analysis_squat.jpg)

---

## 6. Module 3: Temporal tracking and geometry

### 6.1 Joint angles: `angle_between(a, b, c)`

**File:** [`core/geometry.py`](../core/geometry.py)

The angle at joint **b** is computed from the two vectors that leave it:

$$\vec u = a - b,\qquad \vec v = c - b,\qquad \theta = \arccos\!\left(\frac{\vec u\cdot\vec v}{\lVert\vec u\rVert\,\lVert\vec v\rVert}\right)$$

The cosine is clamped to [−1, 1] to avoid floating-point errors, and a zero-length vector returns `NaN` instead of crashing.

| Angle | Points (a, **b**, c) | Used by |
|---|---|---|
| Knee | hip, **knee**, ankle | squat FSM |
| Hip | shoulder, **hip**, knee | squat display, image analysis |
| Ankle | knee, **ankle**, horizontal foot proxy | squat display |
| Elbow | shoulder, **elbow**, wrist | curl FSM |
| Shoulder | hip, **shoulder**, elbow | curl display |

#### 🧪 Simulation 1: `angle_between` (knee angle at a mid-squat)

| Step | Value |
|---|---|
| Points (pixels) | hip=(420.0, 300.0), knee=(520.0, 420.0), ankle=(430.0, 560.0) |
| u = hip − knee | (-100, -120) |
| v = ankle − knee | (-90, 140) |
| u · v | -7800 |
| ‖u‖ · ‖v‖ | 156.2 × 166.4 = 25997.7 |
| cos θ | -0.3000 |
| θ = arccos(cos θ) | **107.5°** |

<sub>Reproduce: <code>python -m scripts.simulate --section geometry</code></sub>

### 6.2 Correcting for the video's aspect ratio: `denormalize_point`

MediaPipe returns coordinates in [0, 1] on **both** axes, but a 1280×720 frame is wider than it is tall. Measuring angles on the normalized numbers would squash the geometry. `denormalize_point` multiplies by the width and height first, which restores real proportions.

#### 🧪 Simulation 2: why `denormalize_point` matters (16:9 video, 1280×720)

| Computed on | Knee angle |
|---|---|
| Normalized [0,1] coordinates (wrong) | 147.9° |
| Pixel coordinates (what the app uses) | **126.1°** |
| Error avoided | 21.8° |

<sub>Reproduce: <code>python -m scripts.simulate --section aspect</code></sub>

### 6.3 Torso lean: `trunk_inclination(shoulder, hip)`

The angle between the hip→shoulder vector and straight up. Because image y grows downwards, "up" is `(0, −1)`. 0° means upright; 90° means horizontal.

#### 🧪 Simulation 3: `trunk_inclination` (hip fixed at (500, 500), torso length 200 px)

| Shoulder position | Trunk inclination | Squat rule (> 45°) |
|---|---|---|
| (500, 300) | 0.0° | ok |
| (568, 312) | 20.0° | ok |
| (641, 359) | 45.0° | ok |
| (673, 400) | 60.0° | excessive_trunk_lean |
| (700, 500) | 90.0° | excessive_trunk_lean |

<sub>Reproduce: <code>python -m scripts.simulate --section trunk</code></sub>

### 6.4 Smoothing and occlusion: `TemporalTracker`

**File:** [`core/tracker.py`](../core/tracker.py)

Raw landmarks jitter by a few pixels from frame to frame. The tracker applies an **exponential moving average** to each visible joint:

$$x_t^{\text{smooth}} = \alpha\,x_t^{\text{raw}} + (1-\alpha)\,x_{t-1}^{\text{smooth}}\qquad(\alpha = 0.4 \text{ by default})$$

A higher α follows the body faster but keeps more noise; a lower α is smoother but lags behind.

When a joint's visibility drops below `min_visibility` (0.5), the tracker **holds its last smoothed position** for up to `max_hold_frames` frames (10 in the app) and lowers its confidence (× 0.9). If it stays hidden longer, the joint is **dropped**, so stale positions are never used for counting.

```mermaid
stateDiagram-v2
    direction LR
    [*] --> Visible
    Visible --> Visible: visibility ≥ 0.5 / EMA update
    Visible --> Held: visibility < 0.5
    Held --> Held: still hidden, ≤ max_hold_frames / reuse last position, confidence × 0.9
    Held --> Visible: visible again
    Held --> Dropped: hidden > max_hold_frames
    Dropped --> Visible: visible again (EMA restarts)
```

#### 🧪 Simulation 4: `TemporalTracker` (EMA α = 0.4, hold ≤ 3 frames)

| Frame | True x | Raw x (noisy) | Raw vis | Output x | Output vis | What happened |
|---|---|---|---|---|---|---|
| 0 | 0.500 | 0.489 | 0.9 | 0.489 | 0.90 | smoothed (EMA) |
| 1 | 0.510 | 0.489 | 0.9 | 0.489 | 0.90 | smoothed (EMA) |
| 2 | 0.520 | 0.529 | 0.9 | 0.505 | 0.90 | smoothed (EMA) |
| 3 | 0.530 | 0.504 | 0.9 | 0.505 | 0.90 | smoothed (EMA) |
| 4 | 0.540 | 0.542 | 0.9 | 0.520 | 0.90 | smoothed (EMA) |
| 5 | 0.550 | 0.542 | 0.9 | 0.529 | 0.90 | smoothed (EMA) |
| 6 | 0.560 | 0.533 | 0.2 | 0.529 | 0.81 | occluded → hold last position |
| 7 | 0.570 | 0.570 | 0.2 | 0.529 | 0.81 | occluded → hold last position |
| 8 | 0.580 | 0.552 | 0.2 | 0.529 | 0.81 | occluded → hold last position |
| 9 | 0.590 | 0.586 | 0.2 | — | — | occluded too long → joint dropped |
| 10 | 0.600 | 0.574 | 0.2 | — | — | occluded too long → joint dropped |
| 11 | 0.610 | 0.585 | 0.9 | 0.585 | 0.90 | smoothed (EMA) |

<sub>Reproduce: <code>python -m scripts.simulate --section tracker</code></sub>

<details>
<summary>▶ Other tracker functions</summary>

| Function | What it does |
|---|---|
| `update(raw_frame)` | The EMA/hold logic above. Returns a smoothed `PoseFrame` and stores it in `full_history`. A frame with no person increments `dropped_frames`. |
| `smooth_angle(name, angle)` | Optional angle-level filter: moving `median` or Savitzky–Golay (`savgol`), selected by `smoothing.method` in the config. With the default `ema`, angles pass through unchanged because the coordinates are already smoothed. |
| `trajectory(joint)` | The recent `(t, x, y, visibility)` history of one joint (last 120 samples) |
| `reset()` | Clears all state for a new session |

</details>

### 6.5 Which side of the body to measure: `select_side`

In a side view, the far arm and leg are partly hidden behind the body, and their landmarks are less reliable. `select_side` averages the visibility of the left and right joints and returns the better side. You can also force `left` or `right` in the UI.

In `auto` mode, each exercise keeps the **last 30 frames** (about one second) and passes them to `select_side` through `Exercise._resolve_side`. A single noisy frame therefore cannot make the measured limb jump from one side to the other.

#### 🧪 Simulation 5: `select_side` with history (the `auto` body-side mode)

| Frame | Left vis | Right vis | Single-frame choice | With 30-frame history (used) |
|---|---|---|---|---|
| 0 | 0.9 | 0.6 | left | **left** |
| 1 | 0.9 | 0.6 | left | **left** |
| 2 | 0.9 | 0.6 | left | **left** |
| 3 | 0.9 | 0.6 | left | **left** |
| 4 | 0.55 | 0.92 | right | **left** |
| 5 | 0.9 | 0.6 | left | **left** |
| 6 | 0.9 | 0.6 | left | **left** |
| 7 | 0.9 | 0.6 | left | **left** |

<sub>Reproduce: <code>python -m scripts.simulate --section side</code></sub>

---

## 7. Module 4: Exercise analysis

**Files:** [`core/exercises/base.py`](../core/exercises/base.py), [`squat.py`](../core/exercises/squat.py), [`bicep_curl.py`](../core/exercises/bicep_curl.py), [`core/feedback.py`](../core/feedback.py)

Each exercise is a **finite state machine (FSM)**. A repetition is counted **only if the body passes through every state in order**. Anything else is a **rejected attempt** with a named reason.

Two mechanisms make the FSMs robust to noisy real-world data:

- **Hysteresis.** The threshold for leaving a state differs from the one for entering it (for example, BOTTOM is entered at ≤ 100° but only left at > 110°). Jitter around a single threshold therefore cannot cause flickering or double counting.
- **Arming.** Nothing is counted until the person has been seen in the start position (standing for squats, arm extended for curls). A video that starts mid-movement therefore cannot create a false rejected attempt.

### 7.1 Squat FSM

```mermaid
stateDiagram-v2
    [*] --> STANDING: not armed yet
    note right of STANDING
        Armed once knee ≥ 160°
        (nothing counted before)
    end note
    STANDING --> DESCENDING: knee < 150° (rep starts)
    DESCENDING --> BOTTOM: knee ≤ 100° (depth reached)
    DESCENDING --> STANDING: knee > 150° without reaching BOTTOM ❌ insufficient_depth
    BOTTOM --> ASCENDING: knee > 110° (100° + 10° hysteresis)
    ASCENDING --> STANDING: knee ≥ 160° ✅ VALID REP
    ASCENDING --> DESCENDING: drops > 5° below previous frame while knee < 150° ❌ incomplete_extension
```

While the squat runs, a **form rule** is checked on every frame: trunk inclination > 45° adds the issue `excessive_trunk_lean` to the current rep. The rep still counts, but the issue is recorded and lowers the stability score.

The simulation below feeds a synthetic sequence of knee angles through the **real** `SquatExercise`. The clip starts slightly bent (148°), then shows one full squat, one shallow squat that only reaches 125°, and one deep squat with a 55° forward lean:

#### 🧪 Simulation 6: Squat FSM (bottom ≤ 100.0°, shallow attempt to 125.0°, trunk lean 55° during rep 3)

| Frame | Knee | State | Valid reps | Rejected | Event | Live feedback |
|---|---|---|---|---|---|---|
| 0 | 148° | STANDING | 0 | 0 | waiting for start position |  |
| 1 | 152° | STANDING | 0 | 0 | waiting for start position |  |
| 4 | 172° | STANDING | 0 | 0 |  |  |
| 7 | 139° | DESCENDING | 0 | 0 | STANDING → DESCENDING |  |
| 8 | 128° | DESCENDING | 0 | 0 |  |  |
| 11 | 96° | BOTTOM | 0 | 0 | DESCENDING → BOTTOM |  |
| 12 | 85° | BOTTOM | 0 | 0 |  |  |
| 16 | 117° | ASCENDING | 0 | 0 | BOTTOM → ASCENDING |  |
| 20 | 159° | ASCENDING | 0 | 0 |  |  |
| 21 | 170° | STANDING | 1 | 0 | ASCENDING → STANDING · **VALID REP** |  |
| 24 | 152° | STANDING | 1 | 0 |  |  |
| 25 | 143° | DESCENDING | 1 | 0 | STANDING → DESCENDING |  |
| 28 | 125° | DESCENDING | 1 | 0 |  |  |
| 31 | 152° | STANDING | 1 | 1 | DESCENDING → STANDING · **REJECTED: insufficient_depth** | Go lower — squat depth not reached |
| 32 | 161° | STANDING | 1 | 1 |  |  |
| 36 | 147° | DESCENDING | 1 | 1 | STANDING → DESCENDING | Keep your chest up — reduce forward lean |
| 40 | 100° | BOTTOM | 1 | 1 | DESCENDING → BOTTOM | Keep your chest up — reduce forward lean |
| 44 | 111° | ASCENDING | 1 | 1 | BOTTOM → ASCENDING |  |
| 48 | 158° | ASCENDING | 1 | 1 |  |  |
| 49 | 170° | STANDING | 2 | 1 | ASCENDING → STANDING · **VALID REP** |  |

Rep log:

| # | Valid | Time (s) | Min knee | Max knee | Issues |
|---|---|---|---|---|---|
| 1 | True | 0.7–2.1 | 85° | 170° | — |
| 2 | False | 2.5–3.1 | 125° | 152° | insufficient_depth |
| 3 | True | 3.6–4.9 | 88° | 170° | excessive_trunk_lean |

<sub>Reproduce: <code>python -m scripts.simulate --section squat</code></sub>

What to notice:

- **Frames 0–1:** the knee is at 148°, below the 150° trigger, but the FSM is not armed yet, so no false rejection is logged.
- **Frame 31:** the shallow attempt reverses above 150° without ever reaching BOTTOM, so it is rejected with `insufficient_depth`.
- **Rep 3** counts, but carries the `excessive_trunk_lean` issue that was raised live from frame 36.

### 7.2 Bicep curl FSM

```mermaid
stateDiagram-v2
    [*] --> EXTENDED: not armed yet
    note right of EXTENDED
        Armed once elbow ≥ 150°
    end note
    EXTENDED --> CURLING: elbow < 140° (rep starts, shoulder position saved)
    CURLING --> FLEXED: elbow ≤ 50° (peak contraction)
    CURLING --> EXTENDED: elbow > 140° without reaching FLEXED ❌ incomplete_flexion
    FLEXED --> LOWERING: elbow > 60° (50° + 10° hysteresis)
    LOWERING --> EXTENDED: elbow ≥ 150° ✅ VALID REP
    LOWERING --> CURLING: elbow drops > 5° in one frame while < 140° ❌ incomplete_extension
```

**Form rule, shoulder compensation:** when a rep starts, the shoulder position is saved. On every frame, the shoulder's displacement is divided by the torso length (shoulder-to-hip distance). If it exceeds **0.08** (8% of torso length), the user is swinging the weight, and the rep gets the issue `shoulder_compensation`. Dividing by the torso length makes the rule work at any distance from the camera.

#### 🧪 Simulation 7: Bicep Curl FSM (clean rep, half curl, rep with shoulder swing)

| Frame | Elbow | State | Valid reps | Rejected | Event | Live feedback |
|---|---|---|---|---|---|---|
| 0 | 130° | EXTENDED | 0 | 0 | waiting for start position |  |
| 4 | 126° | CURLING | 0 | 0 | EXTENDED → CURLING |  |
| 8 | 57° | CURLING | 0 | 0 |  |  |
| 9 | 40° | FLEXED | 0 | 0 | CURLING → FLEXED |  |
| 12 | 74° | LOWERING | 0 | 0 | FLEXED → LOWERING |  |
| 16 | 143° | LOWERING | 0 | 0 |  |  |
| 17 | 160° | EXTENDED | 1 | 0 | LOWERING → EXTENDED · **VALID REP** |  |
| 20 | 128° | CURLING | 1 | 0 | EXTENDED → CURLING |  |
| 24 | 80° | CURLING | 1 | 0 |  |  |
| 28 | 144° | EXTENDED | 1 | 1 | CURLING → EXTENDED · **REJECTED: incomplete_flexion** | Curl higher — complete peak contraction |
| 32 | 126° | CURLING | 1 | 1 | EXTENDED → CURLING |  |
| 36 | 57° | CURLING | 1 | 1 |  | Keep your shoulder still — avoid swinging |
| 37 | 40° | FLEXED | 1 | 1 | CURLING → FLEXED | Keep your shoulder still — avoid swinging |
| 40 | 74° | LOWERING | 1 | 1 | FLEXED → LOWERING | Keep your shoulder still — avoid swinging |
| 44 | 143° | LOWERING | 1 | 1 |  |  |
| 45 | 160° | EXTENDED | 2 | 1 | LOWERING → EXTENDED · **VALID REP** |  |

Rep log:

| # | Valid | Min elbow | Max elbow | Issues |
|---|---|---|---|---|
| 1 | True | 40° | 160° | — |
| 2 | False | 80° | 144° | incomplete_flexion |
| 3 | True | 40° | 160° | shoulder_compensation |

<sub>Reproduce: <code>python -m scripts.simulate --section curl</code></sub>

### 7.3 From issue codes to coaching messages: `core/feedback.py`

The FSMs only produce short **issue codes**. `get_feedback_message()` and `format_feedback_list()` translate them into human-readable cues through a fixed dictionary, so the wording can be changed without touching the analysis logic:

| Issue code | When | Message shown |
|---|---|---|
| `insufficient_depth` | Squat reversed before knee ≤ 100° | "Go lower — squat depth not reached" |
| `incomplete_extension` | Next rep started before full lockout | "Stand up fully / extend your arm fully" |
| `excessive_trunk_lean` | Trunk inclination > 45° | "Keep your chest up — reduce forward lean" |
| `incomplete_flexion` | Curl reversed before elbow ≤ 50° | "Curl higher — complete peak contraction" |
| `shoulder_compensation` | Shoulder moved > 8% of torso length | "Keep your shoulder still — avoid swinging" |
| `low_visibility` | Mean visibility of the tracked joints < 0.4, or no person | "Body not fully visible — adjust the camera" |

### 7.4 Session scores: `WorkoutPipeline.compute_session_result()`

**File:** [`core/pipeline.py`](../core/pipeline.py)

After the video, four 0–100 scores are computed from the **valid** reps:

| Score | Formula | Idea |
|---|---|---|
| Form consistency | 100 − 5 × average of std(depth) and std(extension); 80 if only one rep | Every rep should look the same |
| Range of motion | mean(max − min angle) ÷ target × 100, capped at 100 (target 60° squat, 95° curl) | Full movement, not partial reps |
| Stability | 100 − 10 × (issues in valid reps + 2 × rejected attempts) | Clean form, few failed attempts |
| Overall form | weighted average 0.3 / 0.4 / 0.3 (configurable) | One headline number |

With **no valid reps**, every score is 0, so an empty or undetectable video is never reported as "good form". The pipeline also reports mean and 95th-percentile latency per frame and the effective FPS.

#### 🧪 Simulation 8: session scores for the squat set from Simulation 6

| Score | Formula | Inputs | Result |
|---|---|---|---|
| Form consistency | 100 − 5 × mean(std(depth), std(extension)) | std depth 1.5°, std ext 0.0° | 96.2 |
| Range of motion | mean ROM / 60° × 100 (capped at 100) | mean ROM 83.5° | 100.0 |
| Stability | 100 − 10 × (issues in valid reps + 2 × rejected) | 1 issue(s), 1 rejected | 70.0 |
| **Overall form** | 0.3·consistency + 0.4·ROM + 0.3·stability | weights from config | **89.9** |

<sub>Reproduce: <code>python -m scripts.simulate --section scoring</code></sub>

---

## 8. Single-image analysis

**File:** [`core/image_analysis.py`](../core/image_analysis.py), function `analyze_exercise_image(bgr_image, exercise_hint, side_override)`

A photo has no time dimension, so there is no FSM. Instead, the function measures the posture once (`static_image_mode=True`) and runs a decision tree:

```mermaid
flowchart TD
    A[Photo] --> B{Person detected?}
    B -- no --> N["Not detected<br/>+ camera setup tips"]
    B -- yes --> C["Pick side, measure knee, hip, elbow, trunk angles<br/>joints with visibility < 0.5 are NOT measured"]
    C --> D{Exercise chosen<br/>by the user?}
    D -- "Squats / Bicep Curls" --> E[Use that exercise]
    D -- Auto-Detect --> F{"knee < 145°?"}
    F -- yes --> SQ[Squats]
    F -- no --> F2{"knee unknown and hip < 130°?<br/>(feet out of frame)"}
    F2 -- yes --> SQ
    F2 -- no --> G{"elbow < 135°?"}
    G -- yes --> CU[Bicep Curls]
    G -- no --> NE[Standing / neutral]
    SQ --> SQ2["knee ≤ 100°: bottom · < 150°: mid-squat<br/>< 160°: near standing · else: standing<br/>+ trunk lean > 45° warning"]
    CU --> CU2["elbow ≤ 50°: peak · < 150°: mid-curl · else: extended<br/>+ trunk lean > 20° = momentum warning"]
```

The result (`ImageAnalysisResult`) contains the annotated image, the detected exercise, a posture summary, the measured angles, and two lists: **explanations** (what was observed) and **solutions** (what to do).

Angles that cannot be measured reliably (for example, ankles cut off at the bottom of the photo) are **left out** rather than guessed. Previously they defaulted to 0°, which looked like a deep squat.

#### 🧪 Simulation 9: single-image analysis decisions (pose inference mocked)

| Scenario | Measured angles | Detected | Summary | First coaching tip |
|---|---|---|---|---|
| Deep squat photo | knee 90.0°, hip 103.5°, elbow 170.0°, trunk lean 31.5° | Squats | Bottom / Deep Squat Position Detected | Form looks solid in this frame! Keep controlled tempo and steady breat… |
| Half squat photo | knee 125.0°, hip 133.2°, elbow 170.0°, trunk lean 19.3° | Squats | Mid-Squat / Descending Position Detected | Sit your hips back and down slightly further if your knees and ankles … |
| Deep squat, chest dropped | knee 90.0°, hip 80.0°, elbow 170.0°, trunk lean 55.0° | Squats | Bottom / Deep Squat Position Detected | Keep your chest proud, brace your core, and try elevating your heels s… |
| Curl at the top | knee 175.0°, hip 175.8°, elbow 40.0°, trunk lean 1.7° | Bicep Curls | Peak Flexion (Top of Bicep Curl) Detected | Form looks solid in this frame! Keep controlled tempo and steady breat… |
| Curl mid-way | knee 175.0°, hip 175.8°, elbow 100.0°, trunk lean 1.7° | Bicep Curls | Mid-Curl Position Detected | Keep your upper arm pinned to your side and curl smoothly up toward yo… |
| Standing upright | knee 175.0°, hip 175.8°, elbow 170.0°, trunk lean 1.7° | Standing / Neutral Posture | Neutral Standing / General Exercise Posture | Select 'Squats' or 'Bicep Curls' above—or upload a frame mid-movement—… |
| Feet cut off, hint = Squats | elbow 170.0°, trunk lean 31.5° | Squats | Squat Detected — Legs Not Fully Visible | Step back so your whole body (head to feet) fits in the frame, ideally… |

<sub>Reproduce: <code>python -m scripts.simulate --section image</code></sub>

---

## 9. Personalized fitness recommendations

**File:** [`core/recommendations.py`](../core/recommendations.py), function `generate_recommendation_plan(profile)`

This is a **rule-based expert system**, not a machine-learning model. Its stated philosophy is *health-first*: it never sets weight-loss or appearance targets. It focuses on consistency, joint comfort and movement quality.

```mermaid
flowchart LR
    U["UserProfile<br/>weight, height, gender, goal,<br/>level, equipment, days, minutes,<br/>joint-friendly options"] --> C["Clamp inputs<br/>2–6 days, 15–90 min"]
    C --> P1["_pick_squat_variant"] & P2["_pick_curl_variant"] & P3["_pick_push_variant"] & P4["_pick_posterior_chain_variant"] & P5["_pick_conditioning_variant"] & P6["_pick_core_variant"]
    P1 & P2 & P3 & P4 & P5 & P6 --> D["6 day templates<br/>(take the first N days)"]
    D --> O["RecommendationPlan<br/>safety principles · schedule ·<br/>warm-up/cool-down · progression"]
    O --> X["to_markdown() / to_json()"]
```

How the rules adapt the plan:

| Input | Effect |
|---|---|
| **Goal** | Rep ranges and rest: Strength → 8–10 reps, 90 s rest (squat); Endurance → 15–20 reps, 45 s; Staying Active → 10–12 reps, 60 s; Improving Fitness → 10–15 reps |
| **Experience** | Sets: Beginner 2, Intermediate 3, Advanced 4 (squat); beginners get wall/incline push-ups |
| **Equipment** | Bodyweight → bodyweight squat, towel curl; Dumbbells → goblet squat, dumbbell curl; Full gym → barbell or cable options |
| **Knee-friendly** | Box/chair squat; low-impact cycling, rowing or walking |
| **Back-friendly** | Glute bridge instead of Romanian deadlift; dead bug or bird-dog instead of plank |
| **Shoulder-friendly** | Incline push-ups; seated, back-supported curls |
| **Weight ≥ 100 kg** (without knee-friendly selected) | Adds a principle emphasizing low-impact warm-ups and controlled joint loading |
| **Session ≥ 35 min** | Adds a conditioning block to Day 1 |

Squats and curls in the plan are marked **"CV Form Check Available"**, which links the plan back to the Exercise Analysis section.

#### 🧪 Simulation 10: recommendation engine for three profiles

| Profile | Days | Day 1 focus | Day 1 exercises |
|---|---|---|---|
| Beginner, bodyweight, knee-friendly | 3 | Lower Body & Core Stability | Box / Chair Squat (Joint-Friendly) — 2×10–15 reps, rest 60s<br>Glute Bridge — 2×10–12 reps, rest 60s<br>Modified Plank (Knees or Forearms) — 2×20–40 seconds, rest 45s |
| Intermediate, dumbbells, strength | 4 | Lower Body & Core Stability | Goblet Squat — 3×8–10 controlled reps, rest 90s<br>Hip Hinge / Romanian Deadlift (Light–Moderate) — 3×10–12 reps, rest 60s<br>Modified Plank (Knees or Forearms) — 3×20–40 seconds, rest 45s<br>Brisk Walking / Step-Jacks / Low-Impact Intervals — 1×8–12 min moderate pace, rest 0s |
| Advanced, full gym, endurance, back-friendly | 2 | Lower Body & Core Stability | Goblet or Barbell Squat — 4×15–20 steady reps, rest 45s<br>Glute Bridge — 3×15 reps, rest 60s<br>Dead Bug or Bird-Dog — 3×8–10 slow reps per side, rest 45s<br>Brisk Walking / Step-Jacks / Low-Impact Intervals — 1×12–18 min steady pace, rest 0s |

<sub>Reproduce: <code>python -m scripts.simulate --section plan</code></sub>

---

## 10. Try it yourself

### Run the simulations

```bash
python -m scripts.simulate                                   # all 10 simulations
python -m scripts.simulate --section squat                   # just the squat FSM
python -m scripts.simulate --section squat --bottom-max 80   # stricter depth rule
python -m scripts.simulate --section squat --shallow-depth 95
python -m scripts.simulate --section tracker --alpha 0.9     # less smoothing
```

Sections: `geometry`, `aspect`, `trunk`, `tracker`, `side`, `squat`, `curl`, `scoring`, `image`, `plan`.

### Quick quiz

Predict the answer, then open it. The answers come from running the commands above.

<details>
<summary>▶ Q1. The shallow squat in Simulation 6 goes down to 125°. What happens if it goes to 95° instead? (<code>--shallow-depth 95</code>)</summary>

It reaches BOTTOM (≤ 100°), so it becomes a **valid rep**: 3 valid reps, 0 rejected.

```
| # | Valid | Time (s) | Min knee | Max knee | Issues |
| 1 | True  | 0.7–2.1  | 85°      | 170°     | —      |
| 2 | True  | 2.4–3.3  | 95°      | 170°     | —      |
| 3 | True  | 3.6–4.9  | 88°      | 170°     | excessive_trunk_lean |
```

</details>

<details>
<summary>▶ Q2. A coach wants "below parallel" squats and sets <code>bottom_max: 80</code>. How many of the three squats still count?</summary>

**None.** The deepest squat only reaches 85°, so no attempt ever enters BOTTOM. All three are rejected with `insufficient_depth`. This shows why thresholds must match the exercise standard and the camera angle.

```
| # | Valid | Min knee | Issues |
| 1 | False | 85°      | insufficient_depth |
| 2 | False | 125°     | insufficient_depth |
| 3 | False | 88°      | insufficient_depth |
```

</details>

<details>
<summary>▶ Q3. In Simulation 4, what changes with α = 0.9 versus α = 0.1?</summary>

At frame 5 (true x = 0.550): α = 0.9 gives **0.542** (follows the latest noisy reading almost immediately), and α = 0.1 gives **0.503** (very smooth, but lags far behind the real movement). The default 0.4 (**0.529**) is a compromise between responsiveness and stability.

</details>

<details>
<summary>▶ Q4. Why does Simulation 6 not reject anything at frames 0–1, even though 148° is below the 150° "descent" trigger?</summary>

The FSM is **not armed** yet. Counting only starts once the knee has reached the standing threshold (≥ 160°, reached at frame 2 with 165°). Without arming, real clips that begin mid-movement used to log a false `insufficient_depth` at t = 0 s.

</details>

<details>
<summary>▶ Q5. A user stands far from the camera and their shoulder moves 15 px during a curl. Is that "swinging"?</summary>

It depends on body size in the image. The rule compares the displacement with **0.08 × torso length**. If the torso is 150 px tall, the limit is 12 px, so 15 px is flagged. If the torso is 300 px tall (closer to the camera), the limit is 24 px, so 15 px is fine. Normalizing by torso length makes the rule independent of camera distance.

</details>

---

## 11. Results on real videos

The synthetic simulations prove the logic. These results show the whole pipeline (MediaPipe + tracker + FSM) on **real people**, using freely licensed videos from Wikimedia Commons (see [credits](#16-glossary-and-credits)).

| Video | View | Real reps | Counted | Rejected attempts | Overall form |
|---|---|---|---|---|---|
| Squat demonstration (2 squats) | Profile | 2 | **2** | 0 | 98.1 |
| Kettlebell racked squats | Side | 6 | **6** | 1 (genuine partial squat at the end of the clip) | 91.3 |
| Bicep curls (cropped to one person) | Front | ≈ 3 | **3** (same with `auto`, `left` and `right`) | 0–2 | 70–77 |

Squats were counted exactly. Curls filmed from the front still count correctly, but elbow angles are less accurate, because a front view projects the forearm onto the image plane (see [Limitations](#14-limitations)).

### Knee angle over time, from the real 2-squat video

Each point is the knee angle measured by the app every 0.2 s. The two dips are the two squats; the horizontal lines are the 100° depth threshold and the 160° lockout threshold.

```mermaid
xychart-beta
    title "Real video: knee angle (degrees) over time (s)"
    x-axis ["0.0", "0.2", "0.4", "0.6", "0.8", "1.0", "1.2", "1.4", "1.6", "1.8", "2.0", "2.2", "2.4", "2.6", "2.8", "3.0", "3.2", "3.4", "3.6", "3.8", "4.0", "4.2", "4.4", "4.6", "4.8", "5.0", "5.2", "5.4", "5.6", "5.8", "6.0", "6.2", "6.4", "6.6", "6.8", "7.0"]
    y-axis "Knee angle (degrees)" 0 --> 190
    line [148, 166, 179, 179, 179, 180, 173, 142, 110, 85, 68, 52, 48, 57, 73, 93, 126, 160, 176, 175, 177, 178, 169, 127, 99, 77, 58, 50, 54, 72, 90, 116, 151, 178, 178, 180]
    line [100, 100, 100, 100, 100, 100, 100, 100, 100, 100, 100, 100, 100, 100, 100, 100, 100, 100, 100, 100, 100, 100, 100, 100, 100, 100, 100, 100, 100, 100, 100, 100, 100, 100, 100, 100]
    line [160, 160, 160, 160, 160, 160, 160, 160, 160, 160, 160, 160, 160, 160, 160, 160, 160, 160, 160, 160, 160, 160, 160, 160, 160, 160, 160, 160, 160, 160, 160, 160, 160, 160, 160, 160]
```

<details>
<summary>▶ The FSM state at each point of that chart</summary>

| Time (s) | Knee | FSM state |
|---|---|---|
| 0.0 | 148° | STANDING |
| 0.2 | 166° | STANDING |
| 0.4 | 179° | STANDING |
| 0.6 | 179° | STANDING |
| 0.8 | 179° | STANDING |
| 1.0 | 180° | STANDING |
| 1.2 | 173° | STANDING |
| 1.4 | 142° | DESCENDING |
| 1.6 | 110° | DESCENDING |
| 1.8 | 85° | BOTTOM |
| 2.0 | 68° | BOTTOM |
| 2.2 | 52° | BOTTOM |
| 2.4 | 48° | BOTTOM |
| 2.6 | 57° | BOTTOM |
| 2.8 | 73° | BOTTOM |
| 3.0 | 93° | BOTTOM |
| 3.2 | 126° | ASCENDING |
| 3.4 | 160° | STANDING |
| 3.6 | 176° | STANDING |
| 3.8 | 175° | STANDING |
| 4.0 | 177° | STANDING |
| 4.2 | 178° | STANDING |
| 4.4 | 169° | STANDING |
| 4.6 | 127° | DESCENDING |
| 4.8 | 99° | BOTTOM |
| 5.0 | 77° | BOTTOM |
| 5.2 | 58° | BOTTOM |
| 5.4 | 50° | BOTTOM |
| 5.6 | 54° | BOTTOM |
| 5.8 | 72° | BOTTOM |
| 6.0 | 90° | BOTTOM |
| 6.2 | 116° | ASCENDING |
| 6.4 | 151° | ASCENDING |
| 6.6 | 178° | STANDING |
| 6.8 | 178° | STANDING |
| 7.0 | 180° | STANDING |

Rep 1: 1.4 s → 3.4 s (min 47°, max 160°) ✅ · Rep 2: 4.5 s → 6.5 s (min 50°, max 163°) ✅

</details>

An annotated frame from the kettlebell video at the bottom of rep 3, as written by the CLI's output video:

![Video HUD: state BOTTOM, rep counter, angles](images/video_hud_bottom.jpg)

---

## 12. Dashboard, CLI and evaluation tools

| Entry point | File | What it does |
|---|---|---|
| Streamlit home | [`app/Home.py`](../app/Home.py) | Landing page with links to every section |
| Exercise Analysis page | [`app/pages/1_Exercise_Analysis.py`](../app/pages/1_Exercise_Analysis.py) | Image mode (`analyze_exercise_image`), or video/sample mode (`WorkoutPipeline.run()` streamed frame by frame, live telemetry, then the session report) |
| Live Workout Coach page | [`app/pages/3_Live_Workout.py`](../app/pages/3_Live_Workout.py) | Browser camera → `LiveCoach` in real time, live stats panel, then the session report (see [§12.1](#121-live-workout-coach)) |
| Session report | [`app/components/session_report.py`](../app/components/session_report.py) | `render_session_report()`: score tiles, gauge, radar and trajectory charts, a rep table, and CSV/JSON download (shared by both pages) |
| Fitness Recommendations page | [`app/pages/2_Fitness_Recommendations.py`](../app/pages/2_Fitness_Recommendations.py) | Form → `generate_recommendation_plan` → plan with Markdown/JSON download |
| Charts | [`app/components/charts.py`](../app/components/charts.py) | `create_angle_trajectory_chart` (angle curve with threshold lines and green/red rep windows), `create_radar_score_chart`, `create_gauge_chart` (Plotly) |
| Sidebar | [`app/components/sidebar.py`](../app/components/sidebar.py) | Navigation and a summary of the last session |
| Headless CLI | [`run_kaggle.py`](../run_kaggle.py) | `process_video_headless()`: annotated MP4 + session JSON + reps CSV, with no display needed (Kaggle, servers) |
| Evaluation | [`evaluation/evaluate.py`](../evaluation/evaluate.py), [`metrics.py`](../evaluation/metrics.py) | Runs a labelled set of videos and reports the repetition error \|N<sub>pred</sub> − N<sub>real</sub>\| and its MAE, latency and FPS, visibility, and per-phase precision/recall/F1, grouped by lighting, camera angle and occlusion |
| Demo generator | [`scripts/generate_demo_video.py`](../scripts/generate_demo_video.py) | Draws stick-figure videos. **UI smoke test only:** MediaPipe does not recognize a stick figure as a person. |
| Simulations | [`scripts/simulate.py`](../scripts/simulate.py) | Every table in this document |

```bash
streamlit run app/Home.py                                     # dashboard
python run_kaggle.py --video my_squats.mp4 --exercise Squats  # headless
pytest -q                                                     # 47 unit tests
```

### 12.1 Live Workout Coach

The live page streams the **browser's camera** to the Python server over **WebRTC** (library: [`streamlit-webrtc`](https://github.com/whitphx/streamlit-webrtc)), runs every frame through the *same* pipeline as a video file, and streams the annotated frame back, typically at 25–30 FPS on a laptop CPU.

```mermaid
sequenceDiagram
    participant B as Browser camera
    participant W as WebRTC worker thread
    participant C as LiveCoach (lock)
    participant S as Streamlit script
    B->>W: video frame
    W->>C: process(bgr)
    C->>C: mirror, downscale to 640 px, WorkoutPipeline.process_frame()
    C-->>W: annotated frame
    W-->>B: video with skeleton and HUD
    loop every 0.25 s while playing
        S->>C: snapshot()
        C-->>S: reps, state, feedback, angles, FPS
    end
    S->>C: finish() after Stop
    C-->>S: SessionResult, shown with the same report as video files
```

| Piece | File | What it does |
|---|---|---|
| `WorkoutPipeline.process_frame(idx, t, bgr)` | [`core/pipeline.py`](../core/pipeline.py) | One frame through Modules 2–4. `run()` calls it in a loop for files; the live session calls it per camera frame, so both paths share every rule. |
| `LiveSession` | [`core/live.py`](../core/live.py) | One workout: optional **mirror** (selfie view), downscale to 640 px wide for speed, clock-based timestamps, FPS estimate, and a 600-point history of the main angle (knee or elbow) for the live chart. |
| `LiveCoach` | [`core/live.py`](../core/live.py) | Thread-safe front end. Camera frames arrive on a background thread while the page reads counters on another, so every call takes a lock. It creates a session on the first frame, so pressing **Start** after **Stop** begins a new workout. `finish()` returns the report, or nothing for sessions under ~1 s (`MIN_FRAMES_FOR_REPORT = 30`). |
| `LiveSnapshot` | [`core/live.py`](../core/live.py) | Read-only copy of reps, rejects, state, feedback, angles, FPS and the last rep, for the stats panel. |

**On the page:** pick the exercise, body side and a **target rep count** (balloons when you reach it). **Mirror view** flips the image like a mirror, which does not change any angle. **Fast mode** uses the lighter pose model (`model_complexity=0`). **Restart counter** zeroes the workout without stopping the camera. Changing a setting starts a new workout.

> **Tested end to end:** headless Chrome fed the real 2-squat video in as its camera (looping): 6/6 squats counted, 98.5 % form score in a clean run. The live path gives the same reps as file analysis on the same frames (`tests/test_live.py` checks the counting, the report and the reset rules with a scripted pose).


---

## 13. Configuration reference

All thresholds live in [`config/thresholds.yaml`](../config/thresholds.yaml) and are loaded by `load_config()` ([`core/config.py`](../core/config.py)). A deep merge means a YAML file only needs the values you want to change; the rest come from `DEFAULT_CONFIG`.

| Key | Default | Meaning |
|---|---|---|
| `smoothing.method` | `ema` | `ema`, `median` or `savgol` |
| `smoothing.alpha` | 0.4 | EMA weight of the newest frame |
| `smoothing.window` | 7 | Window size for `median` / `savgol` |
| `visibility.min_visibility` | 0.5 | Below this, a joint counts as occluded; also MediaPipe's detection and tracking confidence |
| `visibility.max_hold_frames` | 10 | How long an occluded joint keeps its last position |
| `squat.standing_min` | 160° | Lockout = rep complete; also arms the FSM |
| `squat.descent_start` | 150° | Rep starts below this |
| `squat.bottom_max` | 100° | Required depth |
| `squat.ascent_hysteresis` | 10° | Leave BOTTOM only above 110° |
| `squat.trunk_lean_max` | 45° | Forward-lean warning |
| `squat.count_incomplete_extension` | false | If true, an un-locked-out rep is not rejected |
| `bicep_curl.extended_min` | 150° | Full extension = rep complete; also arms the FSM |
| `bicep_curl.curling_start` | 140° | Rep starts below this |
| `bicep_curl.flexed_max` | 50° | Required peak contraction |
| `bicep_curl.lowering_start` | 60° | Leave FLEXED only above this |
| `bicep_curl.shoulder_drift_max` | 0.08 | Allowed shoulder movement as a fraction of torso length |
| `scoring.weights` | 0.3 / 0.4 / 0.3 | Consistency / ROM / stability weights |

---

## 14. Limitations

| Limitation | Why | Mitigation |
|---|---|---|
| One person per frame | MediaPipe Pose tracks a single body | Film one person; crop the video |
| Angles are 2D projections | A single camera has no depth, so a front-view curl can read an impossible ~10° elbow | Film in a side or 45° view (as the app recommends) |
| Fixed thresholds | Body proportions and exercise standards differ | Edit `config/thresholds.yaml` |
| Stick-figure demos are not detected | MediaPipe needs a real human image | Use real recordings for testing and evaluation |
| Browser camera needs a secure page | Browsers only allow camera access on `https://` or `localhost` | Open the app at `localhost`; for a phone on the same network or a hosted copy, serve it over HTTPS |
| Live video goes through the server | Pose estimation runs in Python, not in the browser | Fine on a laptop; a hosted copy needs CPU per user and may need a TURN server behind strict firewalls |

---

## 15. Function reference

<details>
<summary>▶ core/ (engine)</summary>

| Module | Function / class | Purpose |
|---|---|---|
| `config.py` | `load_config(path=None)` | Defaults deep-merged with `config/thresholds.yaml` |
| `models.py` | `Keypoint`, `PoseFrame`, `FrameResult`, `RepEvent`, `SessionResult.to_dict()/to_json()` | Data contracts between modules |
| `video_input.py` | `FileVideoSource`, `WebcamVideoSource`, `VideoOpenError` | Module 1 |
| `live.py` | `LiveCoach.process()/snapshot()/finish()/reset()/configure()`, `LiveSession`, `LiveSnapshot`, `LiveFrameSource` | Real-time browser-camera sessions |
| `pose_estimator.py` | `PoseEstimator.process_frame()`, `.draw_skeleton()`, `.close()`, `_ascii()` | Module 2 |
| `tracker.py` | `TemporalTracker.update()`, `.smooth_angle()`, `.trajectory()`, `.reset()` | Module 3: smoothing and occlusion |
| `geometry.py` | `angle_between()`, `denormalize_point()`, `trunk_inclination()`, `select_side()` | Module 3: geometry |
| `exercises/base.py` | `Exercise` (abstract): `update()`, `reset()`, `rep_count`, `_resolve_side()` | Common FSM state, arming, sticky side |
| `exercises/squat.py` | `SquatExercise.update()`, `._advance_fsm()` | Squat FSM + trunk-lean rule |
| `exercises/bicep_curl.py` | `BicepCurlExercise.update()`, `._advance_fsm()` | Curl FSM + shoulder-drift rule |
| `exercises/__init__.py` | `EXERCISE_REGISTRY`, `create_exercise(name, config)` | Factory: add a new exercise by registering one class |
| `feedback.py` | `get_feedback_message()`, `format_feedback_list()` | Issue code → coaching text |
| `pipeline.py` | `WorkoutPipeline.run()`, `.process_frame()`, `.run_to_completion()`, `.compute_session_result()` | Orchestration, latency, scores |
| `image_analysis.py` | `analyze_exercise_image()`, `ImageAnalysisResult` | Single-photo analysis |
| `recommendations.py` | `UserProfile`, `generate_recommendation_plan()`, `_pick_*_variant()`, `RecommendationPlan.to_markdown()/to_json()` | Fitness plan rules |

</details>

<details>
<summary>▶ evaluation/ and scripts/</summary>

| File | Function | Purpose |
|---|---|---|
| `evaluation/metrics.py` | `compute_rep_error()` | \|N<sub>pred</sub> − N<sub>real</sub>\| |
| | `compute_phase_classification_metrics()` | Per-state precision, recall, F1 against frame labels |
| | `compute_performance_metrics()` | Mean and p95 latency, FPS |
| | `compute_robustness_metrics()` | Mean visibility, dropped-frame percentage |
| `evaluation/evaluate.py` | `run_evaluation(gt_csv, video_dir, out)` | Batch benchmark → CSV + Markdown report |
| `run_kaggle.py` | `process_video_headless()` | CLI processing with annotated video and exports |
| `scripts/simulate.py` | `sim_*()` | The simulations in this document |
| `scripts/generate_demo_video.py` | `generate_squat_video()`, `generate_curl_video()` | Stick-figure videos (UI smoke tests) |

</details>

<details>
<summary>▶ How to add a new exercise (e.g. overhead press)</summary>

1. Create `core/exercises/overhead_press.py` with a class extending `Exercise`. In `update()`, call `self._resolve_side()`, compute the angles with `core.geometry`, and advance your own FSM (call it from a method like `_advance_fsm`, and respect `self._armed`).
2. Register it: `EXERCISE_REGISTRY["Overhead Press"] = OverheadPressExercise` in `core/exercises/__init__.py`.
3. Add its thresholds to `config/thresholds.yaml` and its issue messages to `core/feedback.py`.
4. Add a synthetic-angle unit test like `tests/test_squat_fsm.py`.

No changes are needed in the pipeline, the tracker or the dashboard.

</details>

---

## 16. Glossary and credits

| Term | Meaning |
|---|---|
| Landmark / keypoint | A body joint position predicted by the pose model |
| Visibility | The model's confidence (0–1) that a landmark is visible in the image |
| EMA | Exponential moving average: smoothing that weights recent values more |
| FSM | Finite state machine: a fixed set of states with rules for moving between them |
| Hysteresis | Different thresholds for entering and leaving a state, to prevent flicker |
| Arming | Waiting for the start position before counting |
| ROM | Range of motion: max angle − min angle within a rep |
| Profile / sagittal view | Filming from the side |

**Media credits** (used only for testing and for the illustrations in this document):

- *Marine Corps officer candidate participate in physical training* — U.S. Marine Corps photo by Lance Cpl. Phuchung Nguyen, public domain, via Wikimedia Commons. Annotated by Smart Gym Assistant.
- *Squat - exercise demonstration video* — FitnessScape, CC BY 3.0, via Wikimedia Commons. Knee-angle data extracted by Smart Gym Assistant.
- *Kettlebell Racked Squats (side view)* — Taco fleur, CC BY-SA 4.0, via Wikimedia Commons. The annotated frame `images/video_hud_bottom.jpg` is a derivative shared under CC BY-SA 4.0.

**Authors:** Loua Ben Afia & Abir Rouag · **Supervisor:** Dr. Rihab Laajili, Polytechnic Institute · Computer Engineering — Visual Tracking & Intelligent Applications (2026–2027)
