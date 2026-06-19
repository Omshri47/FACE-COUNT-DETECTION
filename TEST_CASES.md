# Test Cases for Face Count Detection Monitoring Module

> Note: Run `python face_count_detection_monitor.py` and observe both:
> 1) Console JSON output (`{"face_count": X}`)
> 2) On-screen green boxes + area labels.

## How to Validate
1. Start the script.
2. Move in/out of the camera view.
3. Compare expected vs printed `face_count` per frame.

## Scenarios

### 1) Single Face (Normal)
**Setup:** Stand ~0.5–1.5m from the webcam, face facing camera.
- **Expected:** `face_count` remains `1` consistently.
- **Visual:** One green bounding box with area label.

### 2) Two Faces (Normal)
**Setup:** Two people visible within the frame.
- **Expected:** `face_count` becomes `2`.
- **Visual:** Two green bounding boxes.

### 3) Background Poster / Screen Artifact
**Setup:** Place a high-contrast poster/screen behind the camera (no face present).
- **Expected:** `face_count` should be `0` most/all of the time.
- **Why:** `MIN_FACE_AREA` and `CONFIDENCE_THRESHOLD` should reject poster-like detections.

### 4) Faint Reflection
**Setup:** Turn off room lights slightly and introduce reflective glass/water behind you.
- **Expected:** Weak detections are filtered; `face_count` should be stable and not spike.
- **Why:** `CONFIDENCE_THRESHOLD = 0.75` reduces reflection-based false positives.

### 5) Camera Blockage / Extreme Artifact
**Setup:** Cover most of the camera lens with a hand or large object.
- **Expected:** `face_count` should be `0` because detections will likely exceed `MAX_FACE_AREA`.

## Capturing Test Evidence (Images/GIFs)
To create evidence images for these scenarios, take a screenshot of:
- The console output line(s)
- The on-screen bounding boxes

Create image files and place them under a `test_images/` folder.

Example filenames:
- `test_images/01_single_face.png`
- `test_images/02_two_faces.png`
- `test_images/03_poster_artifact.png`
- `test_images/04_faint_reflection.png`
- `test_images/05_camera_blockage.png`


