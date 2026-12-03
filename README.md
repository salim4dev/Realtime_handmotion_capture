# Real time AI Hand Motion Capture: Webcam to a Rigged Hand in Blender

A computer vision project that tracks a hand with MediaPipe and reproduces its finger movements on a rigged 3D hand in Blender in real time from a webcam.(or a video file)

![Demo](docs/demo3.gif)

*Demo of the hand tracking and the animated Blender hand.*

## Overview

1. Detect the 21 hand landmarks with MediaPipe Hand Landmarker.
2. Extract the 3D world landmarks for every frame.
3. Export the motion data to a JSON file (offline mode), or stream it over UDP (real-time mode).
4. In Blender, rotate each finger bone so that it points in the direction measured by MediaPipe.

This is an experimental pipeline exploring accessible, AI-based hand tracking for 3D animation.

## Features

- Hand detection from a video file or a webcam
- 21 landmarks per hand, with 3D world coordinates
- Annotated output video with the detected hand drawn on it
- JSON export (frame, timestamp, handedness, landmarks)
- Blender retargeting by bone directions, expressed in the palm's frame of reference
- Real-time mode: webcam, UDP, then Blender (experimental)
- Causal One Euro filter in real time to reduce jitter without adding much lag

## Pipeline

```
Offline mode
  Video -> MediaPipe Hand Landmarker -> hand_data.json -> Blender script -> Animated hand

Real-time mode
  Webcam -> MediaPipe Hand Landmarker -> UDP (127.0.0.1) -> Blender timer -> Animated hand
```

## Project Structure

```
Hand_Motion_Capture/
|
|-- requirements.txt
|-- README.md
|
|-- scripts/
|   |-- stream_hand.py              # webcam -> UDP stream (real time)
|   |-- blender_hand_live.py        # Blender: UDP -> live pose
|
|-- models/
|   |-- hand_landmarker.task
|
|-- videos/
|   |-- input/
|
|-- outputs/
|
|-- docs/
    |-- demo.gif
```


## Requirements

- Windows 10 or Windows 11
- Python 3.13
- Blender 5.3 (the scripts use the Python API from the Scripting tab)
- OpenCV, MediaPipe, NumPy
- A **rigged hand** in Blender, with 4 bones per finger (metacarpal + 3 phalanges), in a flat open rest pose

The hand model used during development is not included. Any rigged hand works, once the bone names are set in the `FINGERS` dictionary of the Blender scripts.

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/AI-Hand-Motion-Capture.git
cd AI-Hand-Motion-Capture
```

Replace `YOUR_USERNAME` with your GitHub username.

### 2. Create a virtual environment

```bash
python -m venv venv
```

Activate it in PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

If PowerShell blocks script execution, run:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
```

Then activate the environment again.

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

## MediaPipe Model

Download the **Hand Landmarker** model from the official [MediaPipe Hand Landmarker documentation](https://ai.google.dev/edge/mediapipe/solutions/vision/hand_landmarker) and place it at:

```
models/hand_landmarker.task
```

## Usage: Offline Mode (video file)

### 1. Add an input video

Place a video of a hand at:

```
videos/input/input_hand.mp4
```

(or change `VIDEO_PATH` at the top of `scripts/detect_hand.py`).

For best results: the whole hand visible, 30 to 50 cm from the camera, good lighting, a plain background and slow, clear movements.

### 2. Run the detection

```bash
python scripts/detect_hand.py
```

### 3. Generated outputs

| File | Description |
|---|---|
| `outputs/hand_data.json` | 3D hand landmarks for each frame where a hand was detected |
| `outputs/video_hand.mp4` | Input video with the detected hand drawn on it |

```json
[
  {
    "frame": 0,
    "timestamp_ms": 0,
    "handedness": "Right",
    "landmarks": [
      { "id": 0, "x": 0.0074, "y": 0.0971, "z": -0.0138 }
    ]
  }
]
```

### 4. Animate the hand in Blender

1. Open your `.blend` file containing the rigged hand.
2. In the **Scripting** tab, open `scripts/blender_hand_retarget.py`.
3. Set the parameters at the top of the script:

| Parameter | Description |
|---|---|
| `JSON_PATH` | Path to `outputs/hand_data.json` |
| `ARM_NAME` | Name of the hand armature |
| `FPS` | Frame rate of the Blender scene (30) |
| `MAX_FRAMES` | Number of entries to process (`None` = all, e.g. `100` to test) |
| `SMOOTH` | Smoothing window on the landmarks (0 = none) |
| `MIRROR` | Set to `True` if the fingers bend toward the back of the hand |
| `FINGERS` | Bone names of each finger |

4. Run the script, then press `Space` to play the animation.

## Usage: Real-Time Mode (experimental)

The detection runs **outside** Blender and sends the landmarks to Blender over UDP on the local machine. This avoids installing MediaPipe in Blender's own Python and keeps Blender responsive.

1. In Blender, run `scripts/blender_hand_live.py`. The console prints that it is listening on port 9000.
2. In a terminal, start the webcam stream:

```bash
python scripts/stream_hand.py
```

3. Move your hand in front of the webcam. Press `Q` in the preview window to stop the stream.
4. To stop Blender from listening, set `RUN = False` at the top of the Blender script and run it again.

Useful settings in the Blender script:

| Parameter | Description |
|---|---|
| `MIN_CUTOFF` | Lower = smoother when the hand is still |
| `BETA` | Higher = less lag when the hand moves quickly |
| `VIEWPORT_MULTIRES` | Viewport Multires level during the live session (restored on stop) |
| `RECORD` | Also record keyframes while running |

## How the Retargeting Works

Copying landmark positions onto a rig does not work, because every hand has its own proportions and bone axes. Instead:

- A **palm frame** (wrist, base of the fingers, hand width) is built from the MediaPipe landmarks and from the rest pose of the rig. Directions are converted from one frame to the other, so the orientation of the hand in the video and the axes of the rig do not matter.
- Each finger has 4 bones and MediaPipe gives 4 segments per finger. Every bone is **rotated to point in the direction of its segment**, from parent to child. Only directions matter, so bones never stretch.
- The metacarpals of the index, middle, ring and pinky follow the palm, because MediaPipe is not precise enough to move them. The thumb is driven from its first joint.
- Constraints that would overwrite the pose (Copy Rotation, IK) are muted on the finger bones.
- In real time, rotations are computed with matrix math from the rest pose (no scene update per bone), which keeps each update fast.

## Technical Notes

MediaPipe provides two kinds of landmark coordinates:

- **Normalized image landmarks**: coordinates relative to the image.
- **World landmarks**: estimated 3D coordinates in meters, centered on the hand.

This project uses the world landmarks. They describe an estimated 3D pose, not an exact physical reconstruction. The handedness label (`Left` or `Right`) assumes a mirrored image, so it can look inverted on a normal video. The retargeting does not depend on it.

## Current Limitations

- Estimation from a single camera: depth is approximate, and fingers can look flatter than in reality.
- Hidden fingers (behind the palm or other fingers) can be estimated inaccurately.
- The wrist orientation and the position of the hand in space are not applied yet: only the fingers move.
- The thumb is the least accurate part.
- One hand at a time.
- Real-time latency adds up (webcam, detection, network, Blender).
- The rig needs 4 bones per finger and a bone mapping.
- Prototype under development.

## Future Improvements

- Apply the wrist orientation from the palm landmarks
- Hand position in space from the image landmarks
- Finger spread (side-to-side movement)
- Two-hand support
- Gesture recognition and presets
- Support for more hand rigs

## Project Status

This project is an ongoing experiment in AI-assisted hand tracking and 3D animation. The offline pipeline and the real-time stream are implemented. Their results still need to be tuned on more videos and hand rigs.

## Author

Created as a personal project exploring computer vision, 3D animation and AI-based motion capture.
