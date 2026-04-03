"""
capture_faces.py – Capture and store face images for a new student.

Usage:
    python -m src.capture_faces
  or via main.py menu (option 1).

The script:
  1. Asks for student name and ID.
  2. Opens the webcam.
  3. Detects faces using Haar Cascade.
  4. Saves NUM_SAMPLES preprocessed face images to data/{name}_{id}/.
  5. Shows a live preview with capture progress.
"""

import os
import cv2
from src.utils import (
    DATA_DIR,
    get_face_cascade,
    detect_faces,
    preprocess_face,
    ensure_dirs,
)

# Number of face samples to capture per student
NUM_SAMPLES: int = 50


def capture_faces(name: str = "", student_id: str = "") -> None:
    """
    Capture face images from webcam for a student.

    Args:
        name       : Student's full name.  Prompted if empty.
        student_id : Student's unique ID.  Prompted if empty.
    """
    ensure_dirs()

    # ---- Get student info ----
    if not name:
        name = input("Enter student name: ").strip()
    if not student_id:
        student_id = input("Enter student ID  : ").strip()

    if not name or not student_id:
        print("[capture_faces] Name and ID cannot be empty. Aborting.")
        return

    # Sanitise folder name (replace spaces with underscores)
    folder_name = f"{name.replace(' ', '_')}_{student_id}"
    save_dir    = os.path.join(DATA_DIR, folder_name)
    os.makedirs(save_dir, exist_ok=True)

    print(f"\n[capture_faces] Saving images → {save_dir}")
    print(f"[capture_faces] Will capture {NUM_SAMPLES} samples.")
    print("[capture_faces] Press 'q' to quit early.\n")

    # ---- Open webcam ----
    # Use DirectShow backend on Windows to avoid MSMF errors (-1072875772)
    cap     = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    cascade = get_face_cascade()
    count   = 0

    if not cap.isOpened():
        print("[capture_faces] ERROR: Cannot open webcam (index 0).")
        print("               Try connecting a webcam and re-running.")
        return

    # Allow camera sensor to warm up (discard first few frames)
    for _ in range(5):
        cap.read()

    while count < NUM_SAMPLES:
        ret, frame = cap.read()
        if not ret:
            print("[capture_faces] ERROR: Failed to read frame. Exiting.")
            break

        gray  = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = detect_faces(gray, cascade)

        for (x, y, w, h) in faces:
            face_crop  = frame[y:y + h, x:x + w]
            processed  = preprocess_face(face_crop)

            # Save to disk
            img_path = os.path.join(save_dir, f"{count:04d}.jpg")
            cv2.imwrite(img_path, processed)
            count += 1

            # Draw bounding box + progress
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
            cv2.putText(
                frame,
                f"Captured: {count}/{NUM_SAMPLES}",
                (x, y - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2,
            )

        # Overlay instructions
        cv2.putText(
            frame,
            f"Student: {name} ({student_id})  |  Samples: {count}/{NUM_SAMPLES}",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (255, 255, 0),
            2,
        )
        cv2.putText(
            frame,
            "Press 'q' to quit",
            (10, 60),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (200, 200, 200),
            1,
        )

        cv2.imshow("Capture Faces – Smart Attendance System", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            print("[capture_faces] Capture aborted by user.")
            break

    cap.release()
    cv2.destroyAllWindows()

    if count >= NUM_SAMPLES:
        print(f"\n[capture_faces] ✓ Captured {count} images for '{name}' ({student_id}).")
        print(f"[capture_faces] ✓ Run 'Train Model' to update the recogniser.")
    else:
        print(f"\n[capture_faces] Partial capture: {count}/{NUM_SAMPLES} images saved.")


# Allow running as a standalone script
if __name__ == "__main__":
    capture_faces()
