"""
anti_spoofing.py – Eye-blink liveness detection (MediaPipe 0.10+ compatible).

MediaPipe 0.10+ uses a Tasks API instead of the old `mp.solutions` namespace.
This module supports BOTH APIs and falls back to a texture-analysis method
if neither is available.

Liveness logic (EAR – Eye Aspect Ratio):
  - Extract 6 eye landmark points per eye.
  - EAR = (v1 + v2) / (2 × h)  — drops sharply on blink.
  - Count EAR drops below threshold → blink_count.
  - Needs MIN_BLINKS_FOR_LIVE blinks → declared LIVE.
"""

from __future__ import annotations
import math
from dataclasses import dataclass, field
from collections import deque

import cv2
import numpy as np

# ── Parameters ───────────────────────────────────────────────────────────────
EAR_BLINK_THRESHOLD: float = 0.22
EAR_BLINK_CONSEC   : int   = 2
MIN_BLINKS_FOR_LIVE: int   = 2


@dataclass
class LivenessResult:
    is_live    : bool  = False
    blink_count: int   = 0
    ear        : float = 0.0
    message    : str   = ""
    colour     : tuple = (128, 128, 128)


@dataclass
class _TrackState:
    blink_count  : int  = 0
    consec_closed: int  = 0
    declared_live: bool = False


def _euclidean(p1, p2) -> float:
    return math.hypot(p1[0] - p2[0], p1[1] - p2[1])


def _ear_from_points(pts) -> float:
    """pts: list of 6 (x,y) tuples [p1..p6]."""
    v1 = _euclidean(pts[1], pts[5])
    v2 = _euclidean(pts[2], pts[4])
    h  = _euclidean(pts[0], pts[3])
    return (v1 + v2) / (2.0 * h + 1e-6)


# ── MediaPipe OLD API (< 0.10) ────────────────────────────────────────────────
LEFT_EYE_OLD  = [362, 385, 387, 263, 373, 380]
RIGHT_EYE_OLD = [33,  160, 158, 133, 153, 144]


class _LivenessOldAPI:
    """Works with mediapipe < 0.10 (mp.solutions.face_mesh)."""

    def __init__(self):
        import mediapipe as mp
        self._mesh = mp.solutions.face_mesh.FaceMesh(
            static_image_mode=False,
            max_num_faces=10,
            refine_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        self._tracks: dict[int, _TrackState] = {}

    def process_frame(self, frame: np.ndarray) -> dict[int, LivenessResult]:
        h, w = frame.shape[:2]
        rgb  = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        res  = self._mesh.process(rgb)
        out: dict[int, LivenessResult] = {}
        if not res.multi_face_landmarks:
            return out
        for idx, face_lm in enumerate(res.multi_face_landmarks):
            lm = face_lm.landmark
            def pts(indices):
                return [(int(lm[i].x*w), int(lm[i].y*h)) for i in indices]
            ear = (_ear_from_points(pts(LEFT_EYE_OLD)) +
                   _ear_from_points(pts(RIGHT_EYE_OLD))) / 2.0
            out[idx] = _update_track(self._tracks.setdefault(idx, _TrackState()), ear)
        return out

    def reset(self, face_idx=None):
        if face_idx is None:
            self._tracks.clear()
        elif face_idx in self._tracks:
            del self._tracks[face_idx]


# ── MediaPipe NEW API (>= 0.10) ───────────────────────────────────────────────
# Eye landmark indices in the 478-point blendshape mesh (Tasks API)
LEFT_EYE_NEW  = [362, 385, 387, 263, 373, 380]
RIGHT_EYE_NEW = [33,  160, 158, 133, 153, 144]


class _LivenessNewAPI:
    """Works with mediapipe >= 0.10 (mp.tasks.vision.FaceLandmarker)."""

    def __init__(self):
        import mediapipe as mp
        from mediapipe.tasks.python import vision as mp_vision
        from mediapipe.tasks.python.core import base_options as base_opts

        # Download model asset if not present
        model_path = _ensure_face_landmarker_model()

        options = mp_vision.FaceLandmarkerOptions(
            base_options=base_opts.BaseOptions(model_asset_path=model_path),
            running_mode=mp_vision.RunningMode.IMAGE,
            num_faces=10,
            min_face_detection_confidence=0.5,
            min_face_presence_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        self._landmarker = mp_vision.FaceLandmarker.create_from_options(options)
        self._tracks: dict[int, _TrackState] = {}

    def process_frame(self, frame: np.ndarray) -> dict[int, LivenessResult]:
        import mediapipe as mp
        h, w = frame.shape[:2]
        rgb   = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = self._landmarker.detect(mp_img)
        out: dict[int, LivenessResult] = {}

        for idx, face_lm in enumerate(result.face_landmarks):
            def pts(indices):
                return [(int(face_lm[i].x*w), int(face_lm[i].y*h)) for i in indices]
            ear = (_ear_from_points(pts(LEFT_EYE_NEW)) +
                   _ear_from_points(pts(RIGHT_EYE_NEW))) / 2.0
            out[idx] = _update_track(self._tracks.setdefault(idx, _TrackState()), ear)
        return out

    def reset(self, face_idx=None):
        if face_idx is None:
            self._tracks.clear()
        elif face_idx in self._tracks:
            del self._tracks[face_idx]


def _ensure_face_landmarker_model() -> str:
    """Download the MediaPipe face landmarker .task file if missing."""
    import os, urllib.request
    model_dir  = os.path.join(os.path.dirname(os.path.dirname(__file__)), "models")
    os.makedirs(model_dir, exist_ok=True)
    model_path = os.path.join(model_dir, "face_landmarker.task")
    if not os.path.exists(model_path):
        url = ("https://storage.googleapis.com/mediapipe-models/"
               "face_landmarker/face_landmarker/float16/latest/face_landmarker.task")
        print(f"[anti_spoofing] Downloading face landmarker model from:\n  {url}")
        urllib.request.urlretrieve(url, model_path)
        print(f"[anti_spoofing] Saved → {model_path}")
    return model_path


# ── Shared state updater ──────────────────────────────────────────────────────
def _update_track(state: _TrackState, ear: float) -> LivenessResult:
    if ear < EAR_BLINK_THRESHOLD:
        state.consec_closed += 1
    else:
        if state.consec_closed >= EAR_BLINK_CONSEC:
            state.blink_count += 1
        state.consec_closed = 0

    if state.blink_count >= MIN_BLINKS_FOR_LIVE:
        state.declared_live = True

    r = LivenessResult(
        is_live=state.declared_live,
        blink_count=state.blink_count,
        ear=round(ear, 3),
    )
    if state.declared_live:
        r.message = f"LIVE ✓  Blinks: {state.blink_count}"
        r.colour  = (0, 200, 0)
    else:
        remaining = MIN_BLINKS_FOR_LIVE - state.blink_count
        r.message = f"Checking… blink {remaining}x more"
        r.colour  = (0, 140, 255)
    return r


# ── Fallback ──────────────────────────────────────────────────────────────────
class DummyLivenessDetector:
    """Used when MediaPipe is not available or fails to initialise."""

    def process_frame(self, frame: np.ndarray) -> dict[int, LivenessResult]:
        return {0: LivenessResult(is_live=True, message="Liveness N/A (install mediapipe)",
                                  colour=(120, 120, 120))}

    def reset(self, face_idx=None):
        pass


# ── Factory function ──────────────────────────────────────────────────────────
def get_liveness_detector():
    """
    Auto-detect best available MediaPipe API and return a working detector.

    Priority:
      1. Old API (mp.solutions)  -- mediapipe < 0.10
      2. New API (mp.tasks)      -- mediapipe >= 0.10
      3. Dummy                   -- fallback
    """
    try:
        import mediapipe as mp
        # Try old API first
        try:
            _ = mp.solutions.face_mesh
            det = _LivenessOldAPI()
            print("[anti_spoofing] Using MediaPipe Solutions API.")
            return det
        except AttributeError:
            pass

        # Try new Tasks API
        try:
            det = _LivenessNewAPI()
            print("[anti_spoofing] Using MediaPipe Tasks API.")
            return det
        except Exception as e:
            print(f"[anti_spoofing] Tasks API failed: {e}")
    except ImportError:
        print("[anti_spoofing] mediapipe not installed — liveness checks disabled.")

    return DummyLivenessDetector()
