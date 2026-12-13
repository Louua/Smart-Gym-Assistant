# Running Smart Gym Assistant on Kaggle

This directory contains resources to execute the **Smart Gym Assistant** inside Kaggle Notebooks and GPU/CPU environments.

---

## 1. Quick Start on Kaggle (3 Steps)

### Step 1: Clone the Project to Kaggle
In a new Kaggle Notebook (with **Internet: On**):
```python
%cd /kaggle/working
!git clone https://github.com/Louua/Smart-Gym-Assistant.git
%cd /kaggle/working/Smart-Gym-Assistant
```
*Or upload `smart_gym_assistant_kaggle.zip` as a Kaggle Dataset and attach it to your notebook.*

### Step 2: Set Up Python 3.11 & Install Dependencies
Kaggle's default Python may be newer than MediaPipe supports (`mediapipe==0.10.21` needs Python 3.9–3.12 and `protobuf<5`), so we create a Python 3.11 venv:
```bash
!pip install -q uv
!uv venv --clear /kaggle/working/py311 --python 3.11
!uv pip install --python /kaggle/working/py311/bin/python -q \
  mediapipe==0.10.21 "protobuf>=4.25.3,<5" "numpy<2.0.0" \
  opencv-python-headless plotly pyyaml scipy pandas pytest "streamlit>=1.60.0"
```
> **Tip for Kaggle:** We use `opencv-python-headless` to prevent X11/libGL GUI errors and set `MPLBACKEND=Agg` when running scripts so `matplotlib` doesn't fail inside subprocesses.

### Step 3: Run the Analysis Pipeline & Convert to H.264
```bash
!MPLBACKEND=Agg /kaggle/working/py311/bin/python run_kaggle.py \
  --video data/videos/squat_sample.mp4 \
  --exercise Squats \
  --out_video /kaggle/working/squat_annotated.mp4 \
  --out_json /kaggle/working/session.json \
  --out_csv /kaggle/working/reps.csv

# Re-encode to H.264 so the browser <video> player can display it
!ffmpeg -y -loglevel error -i /kaggle/working/squat_annotated.mp4 -vcodec libx264 -pix_fmt yuv420p /kaggle/working/squat_annotated_h264.mp4
```

---

## 2. Using the Ready-to-Run Kaggle Notebook (`smartgymia.ipynb`)

1. Go to [kaggle.com/code](https://www.kaggle.com/code).
2. Click **New Notebook** -> **File** -> **Import Notebook**.
3. Upload `smartgymia.ipynb` (or `kaggle/smart_gym_kaggle.ipynb`).
4. Turn **Internet: On** in Notebook Settings and run the cells.

---

## 3. Running Interactive Streamlit from Kaggle (Cloudflare Tunnel)

To access the full multi-page Streamlit web application from your browser while running on Kaggle:

In a notebook cell:
```python
import os, subprocess, time

!pkill -f streamlit || true

env = os.environ.copy()
env["MPLBACKEND"] = "Agg"

# 1. Start Streamlit in the background
st_proc = subprocess.Popen(
    ["/kaggle/working/py311/bin/streamlit", "run", "app/Home.py", "--server.port=8501", "--server.headless=true"],
    env=env,
)
time.sleep(4)

# 2. Download and launch Cloudflare Tunnel
if not os.path.exists("cloudflared"):
    !wget -q -nc https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64 -O cloudflared
    !chmod +x cloudflared

print("Opening secure public tunnel...")
!./cloudflared tunnel --url http://localhost:8501
```
Cloudflare will output a public URL (e.g. `https://xxxx.trycloudflare.com`). Click the link to open the Streamlit UI in your browser!
