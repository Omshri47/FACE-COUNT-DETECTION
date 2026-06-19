# Face Count Detection Monitoring Module
# Self-contained runnable script.
#
# Run:
#   pip install opencv-python mediapipe
#   python face_count_detection_monitor.py
#
# Controls:
#   Press 'q' to quit.

import json
import sys
from dataclasses import dataclass
from typing import List

import cv2
# MediaPipe import is kept flexible because some environments may have
# a misinstalled/partial `mediapipe` package.
import importlib

mp = importlib.import_module("mediapipe")


# If mediapipe is misinstalled/stubbed, it may not expose solutions.
# In that case, fail fast with a clear error.
if not hasattr(mp, "solutions"):
    raise ImportError(
        "Your current `mediapipe` install does not expose `mediapipe.solutions` "
        "(only `mediapipe.tasks` is present). "
        "Fix by reinstalling a complete MediaPipe package. "
        "Try: .venv\\Scripts\\python.exe -m pip uninstall -y mediapipe && "
        ".venv\\Scripts\\python.exe -m pip install --force-reinstall mediapipe" 
    )




# =========================
# 1) CONFIGURATION CONSTANTS
# =========================
CAMERA_INDEX = 0
FRAME_WIDTH = 640
FRAME_HEIGHT = 480

CONFIDENCE_THRESHOLD = 0.75  # Filter out weak/uncertain detections (e.g., faint reflections)
MIN_FACE_AREA = 3000         # Remove tiny background artifacts (posters/screen-like reflections)
MAX_FACE_AREA = 150000       # Remove extreme boxes (camera blockage/very large false positives)


@dataclass(frozen=True)
class FaceBox:
    """Filtered face detection result."""

    x1: int
    y1: int
    x2: int
    y2: int
    score: float
    area: int


class FaceDetector:
    """MediaPipe Face Detection wrapper with confidence + area filtering."""

    def __init__(self) -> None:
        # Import mediapipe.solutions.face_detection lazily to avoid environments
        # where `mediapipe` is a stub/misinstalled package.
        try:
            import mediapipe.solutions as mp_solutions  # type: ignore

            self._mp_face_detection = mp_solutions.face_detection
        except Exception:
            # Fallback to direct attribute (normal pip install)
            self._mp_face_detection = mp.solutions.face_detection
        # Increase min_detection_confidence to reduce false positives.
        self._detector = self._mp_face_detection.FaceDetection(
            model_selection=0,
            min_detection_confidence=CONFIDENCE_THRESHOLD,
        )

    def process_frame(self, frame_bgr) -> List[FaceBox]:
        """Process a BGR frame, return a list of valid FaceBox objects."""

        # BGR -> RGB required by MediaPipe
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        h, w = frame_rgb.shape[:2]

        results = self._detector.process(frame_rgb)
        if not results.detections:
            return []

        faces: List[FaceBox] = []

        for det in results.detections:
            # MediaPipe detection score
            score = float(det.score[0]) if det.score else 0.0

            # Extra guard (helps mitigate cases where score is not reliable)
            if score < CONFIDENCE_THRESHOLD:
                continue

            bbox = det.location_data.relative_bounding_box

            # Convert relative bbox to pixel coordinates
            x = int(bbox.xmin * w)
            y = int(bbox.ymin * h)
            bw = int(bbox.width * w)
            bh = int(bbox.height * h)

            # Clamp to frame bounds
            x1 = max(0, x)
            y1 = max(0, y)
            x2 = min(w - 1, x + bw)
            y2 = min(h - 1, y + bh)

            box_w = x2 - x1
            box_h = y2 - y1
            if box_w <= 0 or box_h <= 0:
                continue

            area = box_w * box_h

            # Filtering logic:
            # - MIN_FACE_AREA removes small background artifacts (posters/screens)
            # - MAX_FACE_AREA removes extreme false positives (camera blockage, huge regions)
            if area < MIN_FACE_AREA or area > MAX_FACE_AREA:
                continue

            faces.append(FaceBox(x1=x1, y1=y1, x2=x2, y2=y2, score=score, area=area))

        return faces


def main() -> int:
    cap = cv2.VideoCapture(CAMERA_INDEX)
    if not cap.isOpened():
        print("Failed to open webcam.", file=sys.stderr)
        return 1

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)

    face_detector = FaceDetector()

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.resize(frame, (FRAME_WIDTH, FRAME_HEIGHT))

        faces = face_detector.process_frame(frame)
        face_count = len(faces)

        # Required exact JSON format output
        print(json.dumps({"face_count": face_count}))

        # Draw detections
        for f in faces:
            cv2.rectangle(frame, (f.x1, f.y1), (f.x2, f.y2), (0, 255, 0), 2)

            # Display pixel area above the bounding box
            label = str(f.area)
            label_y = max(0, f.y1 - 8)
            cv2.putText(
                frame,
                label,
                (f.x1, label_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 255, 0),
                1,
                cv2.LINE_AA,
            )

        # Overlay total face count (top-left)
        cv2.putText(
            frame,
            f"Faces: {face_count}",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.0,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )

        cv2.imshow("Face Count Detection", frame)

        # Quit on 'q'
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

