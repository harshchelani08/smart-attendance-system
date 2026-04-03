"""
utils.py – Shared utility functions for Smart Attendance System.
Handles preprocessing, label map I/O, date/time formatting,
and Haar Cascade loader.
"""

import os
import pickle
import cv2
import numpy as np
from datetime import datetime


# ---------------------------------------------------------------------------
# Paths (relative to project root assumed to be cwd)
# ---------------------------------------------------------------------------
PROJECT_ROOT   = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR       = os.path.join(PROJECT_ROOT, "data")
MODELS_DIR     = os.path.join(PROJECT_ROOT, "models")
ATTENDANCE_DIR = os.path.join(PROJECT_ROOT, "attendance")
CASCADE_PATH   = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"

LABEL_MAP_FILE     = os.path.join(MODELS_DIR, "labels.pkl")
RECOGNIZER_FILE    = os.path.join(MODELS_DIR, "face_recognizer.yml")
ATTENDANCE_CSV     = os.path.join(ATTENDANCE_DIR, "attendance.csv")
ATTENDANCE_EXCEL   = os.path.join(ATTENDANCE_DIR, "attendance.xlsx")
ATTENDANCE_DB      = os.path.join(ATTENDANCE_DIR, "attendance.db")


# ---------------------------------------------------------------------------
# Face Detection
# ---------------------------------------------------------------------------
def get_face_cascade() -> cv2.CascadeClassifier:
    """Load and return the Haar Cascade face detector."""
    cascade = cv2.CascadeClassifier(CASCADE_PATH)
    if cascade.empty():
        raise FileNotFoundError(
            f"Haar Cascade not found at: {CASCADE_PATH}\n"
            "Make sure opencv-contrib-python is installed correctly."
        )
    return cascade


def detect_faces(gray_frame: np.ndarray,
                 cascade: cv2.CascadeClassifier,
                 scale_factor: float = 1.3,
                 min_neighbors: int = 5,
                 min_size: tuple = (60, 60)) -> list:
    """
    Detect faces in a grayscale frame.

    Returns:
        List of (x, y, w, h) rectangles.
    """
    faces = cascade.detectMultiScale(
        gray_frame,
        scaleFactor=scale_factor,
        minNeighbors=min_neighbors,
        minSize=min_size,
        flags=cv2.CASCADE_SCALE_IMAGE,
    )
    return faces if len(faces) > 0 else []


# ---------------------------------------------------------------------------
# Image Preprocessing
# ---------------------------------------------------------------------------
def preprocess_face(face_img: np.ndarray, target_size: tuple = (180, 180)) -> np.ndarray:
    """
    Convert to grayscale, resize and apply histogram equalization for
    robustness against low-lighting conditions.

    Args:
        face_img  : BGR or grayscale face crop from webcam.
        target_size: (width, height) to resize the face to.

    Returns:
        Preprocessed grayscale face image.
    """
    if len(face_img.shape) == 3:
        gray = cv2.cvtColor(face_img, cv2.COLOR_BGR2GRAY)
    else:
        gray = face_img.copy()

    resized = cv2.resize(gray, target_size, interpolation=cv2.INTER_AREA)
    equalized = cv2.equalizeHist(resized)
    return equalized


# ---------------------------------------------------------------------------
# Label Map I/O
# ---------------------------------------------------------------------------
def save_label_map(label_map: dict) -> None:
    """
    Save the {label_int -> (name, student_id)} mapping to disk.

    Args:
        label_map: Dictionary e.g. {0: ('Alice', 'S001'), 1: ('Bob', 'S002')}
    """
    os.makedirs(MODELS_DIR, exist_ok=True)
    with open(LABEL_MAP_FILE, "wb") as f:
        pickle.dump(label_map, f)
    print(f"[utils] Label map saved → {LABEL_MAP_FILE}")


def load_label_map() -> dict:
    """
    Load and return the label map from disk.

    Returns:
        dict {int: (name, student_id)}

    Raises:
        FileNotFoundError: if labels.pkl does not exist.
    """
    if not os.path.exists(LABEL_MAP_FILE):
        raise FileNotFoundError(
            f"Label map not found: {LABEL_MAP_FILE}\n"
            "Please run 'Train Model' first."
        )
    with open(LABEL_MAP_FILE, "rb") as f:
        return pickle.load(f)


# ---------------------------------------------------------------------------
# Date / Time Helpers
# ---------------------------------------------------------------------------
def get_date() -> str:
    """Return today's date as YYYY-MM-DD."""
    return datetime.now().strftime("%Y-%m-%d")


def get_time() -> str:
    """Return current time as HH:MM:SS."""
    return datetime.now().strftime("%H:%M:%S")


def get_datetime_str() -> str:
    """Return full datetime string YYYY-MM-DD HH:MM:SS."""
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


# ---------------------------------------------------------------------------
# Misc
# ---------------------------------------------------------------------------
def ensure_dirs() -> None:
    """Create all required project directories if they do not exist."""
    for d in [DATA_DIR, MODELS_DIR, ATTENDANCE_DIR]:
        os.makedirs(d, exist_ok=True)
