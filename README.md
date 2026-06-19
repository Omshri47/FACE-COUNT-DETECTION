# Face Count Detection Monitoring Module

A single-file, immediately runnable monitoring script that:
- Captures webcam frames using **OpenCV**
- Detects faces using **MediaPipe Face Detection**
- Counts **live faces per frame**
- Mitigates edge cases (posters/background screens/reflections) via **confidence + bounding-box area filtering**
- Prints the face count in the exact JSON format: `{"face_count": X}`
- Draws green bounding boxes and shows detected face pixel-area above each box

## Requirements
- Python 3.9+ recommended

Install dependencies:

```bash
pip install opencv-python mediapipe
```

## Run
From this folder:

```bash
python face_count_detection_monitor.py
```

- Press **q** to quit.

## Output
Each frame prints one line of JSON to the console:

```json
{"face_count": 2}
```

## Filtering logic (edge-case mitigation)
The detector returns candidate bounding boxes. We keep only faces that satisfy:
- **Confidence score** >= `CONFIDENCE_THRESHOLD` (default `0.75`)
- **Bounding-box pixel area** between:
  - `MIN_FACE_AREA = 3000`
  - `MAX_FACE_AREA = 150000`

This helps remove:
- Small false positives from backgrounds (posters/screens)
- Extremely large artifacts from camera blockage
- Faint reflections (via higher confidence threshold)

## Tuning
Edit values at the top of `face_count_detection_monitor.py` if needed:
- `CONFIDENCE_THRESHOLD`
- `MIN_FACE_AREA`, `MAX_FACE_AREA`


