"""
train_model.py – Train LBPH Face Recognizer on the student dataset.

Usage:
    python -m src.train_model
  or via main.py menu (option 2).

Workflow:
  1. Walk data/ directory (one folder per student).
  2. Load + preprocess each image.
  3. Build label ↔ (name, student_id) mapping.
  4. Train OpenCV LBPH face recognizer.
  5. Save model to models/face_recognizer.yml.
  6. Save label map to models/labels.pkl.
"""

import os
import cv2
import numpy as np

from src.utils import (
    DATA_DIR,
    MODELS_DIR,
    RECOGNIZER_FILE,
    preprocess_face,
    save_label_map,
    ensure_dirs,
)


def load_dataset() -> tuple[list[np.ndarray], list[int], dict]:
    """
    Read all student images from data/ and build training data.

    Expected structure:
        data/
            Alice_S001/
                0000.jpg
                0001.jpg
                ...
            Bob_S002/
                0000.jpg
                ...

    Returns:
        faces     : List of preprocessed grayscale face images (np.ndarray).
        labels    : List of integer label IDs (one per image).
        label_map : dict {label_int: (name, student_id)}.
    """
    faces: list[np.ndarray] = []
    labels: list[int]       = []
    label_map: dict[int, tuple[str, str]] = {}

    student_dirs = sorted(
        [d for d in os.listdir(DATA_DIR) if os.path.isdir(os.path.join(DATA_DIR, d))]
    )

    if not student_dirs:
        raise ValueError(
            f"No student folders found in {DATA_DIR}.\n"
            "Please add students first using 'Add New Student'."
        )

    for label_id, folder_name in enumerate(student_dirs):
        # Folder name format: "Name_ID"  e.g. "Alice_Johnson_S001"
        parts      = folder_name.rsplit("_", 1)
        name       = parts[0].replace("_", " ") if len(parts) == 2 else folder_name
        student_id = parts[1] if len(parts) == 2 else str(label_id)
        label_map[label_id] = (name, student_id)

        student_path = os.path.join(DATA_DIR, folder_name)
        img_files    = [
            f for f in os.listdir(student_path)
            if f.lower().endswith((".jpg", ".jpeg", ".png"))
        ]

        print(f"  [{label_id}] {name} ({student_id}) — {len(img_files)} images")

        for img_file in img_files:
            img_path = os.path.join(student_path, img_file)
            img      = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)

            if img is None:
                print(f"      WARNING: Cannot read {img_path}. Skipping.")
                continue

            processed = preprocess_face(img)
            faces.append(processed)
            labels.append(label_id)

    return faces, labels, label_map


def train_model() -> None:
    """Train the LBPH recognizer and save model + label map to disk."""
    ensure_dirs()

    print("\n[train_model] Loading dataset …")
    try:
        faces, labels, label_map = load_dataset()
    except ValueError as e:
        print(f"[train_model] ERROR: {e}")
        return

    if len(faces) == 0:
        print("[train_model] ERROR: No valid images found. Aborting.")
        return

    print(f"\n[train_model] Total images: {len(faces)} across {len(label_map)} student(s).")
    print("[train_model] Training LBPH face recognizer … (this may take a moment)")

    # Create and train the LBPH recognizer
    recognizer = cv2.face.LBPHFaceRecognizer_create(
        radius=1,
        neighbors=8,
        grid_x=8,
        grid_y=8,
        threshold=80.0,   # predictions above this confidence are labelled Unknown
    )
    recognizer.train(faces, np.array(labels))

    # Save the trained model
    os.makedirs(MODELS_DIR, exist_ok=True)
    recognizer.save(RECOGNIZER_FILE)
    save_label_map(label_map)

    print(f"\n[train_model] ✓ Model saved  → {RECOGNIZER_FILE}")
    print(f"[train_model] ✓ Labels saved → {len(label_map)} student(s) enrolled.")
    print("[train_model] ✓ Training complete. You can now run real-time recognition.")


if __name__ == "__main__":
    train_model()
