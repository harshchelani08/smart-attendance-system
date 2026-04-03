"""
recognize_and_mark.py – Real-time face recognition + attendance marking.

ENHANCEMENTS (v2):
  ✓ Anti-spoofing via MediaPipe EAR blink detection
  ✓ 3-second face-hold rule (MIN_FRAMES_BEFORE_MARK) before marking
  ✓ Confidence threshold + display
  ✓ Session/Subject support (pass --subject on CLI or via GUI)
  ✓ Multi-face handling
  ✓ Histogram equalization preprocessing
  ✓ DirectShow backend on Windows

Usage:
    python -m src.recognize_and_mark
    python -m src.recognize_and_mark --subject "Mathematics"
  or via main.py menu (option 3).
"""

import os
import csv
import cv2
import argparse

from src.utils import (
    ATTENDANCE_CSV,
    RECOGNIZER_FILE,
    get_face_cascade,
    detect_faces,
    preprocess_face,
    load_label_map,
    get_date,
    get_time,
    ensure_dirs,
)
from src.database import init_db, mark_attendance

# ── Tuning ───────────────────────────────────────────────────────────────────
CONFIDENCE_THRESHOLD: float   = 80.0   # LBPH distance; lower = more strict
MIN_FRAMES_BEFORE_MARK: int   = 90     # ~3 seconds at 30 fps
STATUS_DISPLAY_FRAMES: int    = 70     # how long status messages linger
ANTISPOOF_ENABLED: bool       = True   # set False to disable liveness check


# ── CSV helper ────────────────────────────────────────────────────────────────
def append_to_csv(name: str, student_id: str, subject: str = "General") -> None:
    """Append one attendance entry to the CSV file."""
    ensure_dirs()
    header   = ["Name", "Student ID", "Date", "Time", "Subject"]
    row      = [name, student_id, get_date(), get_time(), subject]
    write_hdr = not os.path.exists(ATTENDANCE_CSV)

    with open(ATTENDANCE_CSV, "a", newline="") as f:
        writer = csv.writer(f)
        if write_hdr:
            writer.writerow(header)
        writer.writerow(row)


# ── Drawing helpers ───────────────────────────────────────────────────────────
def _draw_rounded_rect(img, pt1, pt2, color, radius=10, thickness=2):
    """Draw a rectangle with rounded corners."""
    x1, y1 = pt1
    x2, y2 = pt2
    cv2.line(img, (x1 + radius, y1), (x2 - radius, y1), color, thickness)
    cv2.line(img, (x1 + radius, y2), (x2 - radius, y2), color, thickness)
    cv2.line(img, (x1, y1 + radius), (x1, y2 - radius), color, thickness)
    cv2.line(img, (x2, y1 + radius), (x2, y2 - radius), color, thickness)
    cv2.ellipse(img, (x1 + radius, y1 + radius), (radius, radius), 180, 0, 90, color, thickness)
    cv2.ellipse(img, (x2 - radius, y1 + radius), (radius, radius), 270, 0, 90, color, thickness)
    cv2.ellipse(img, (x1 + radius, y2 - radius), (radius, radius), 90, 0, 90, color, thickness)
    cv2.ellipse(img, (x2 - radius, y2 - radius), (radius, radius), 0, 0, 90, color, thickness)


def _confidence_bar(img, x, y, w, confidence, threshold):
    """Draw a small confidence score bar under the face box."""
    bar_w   = w
    ratio   = max(0, min(1, 1 - confidence / (threshold * 1.5)))
    filled  = int(bar_w * ratio)
    color   = (0, int(200 * ratio), int(200 * (1 - ratio)))
    cv2.rectangle(img, (x, y), (x + bar_w, y + 6), (40, 40, 40), cv2.FILLED)
    cv2.rectangle(img, (x, y), (x + filled, y + 6), color, cv2.FILLED)


# ── Main recognition loop ─────────────────────────────────────────────────────
def run_recognition(subject: str = "General") -> None:
    """
    Open webcam and run continuous face recognition + attendance marking.
    Press 'q' to quit, 's' to toggle anti-spoofing.
    """
    ensure_dirs()

    # ── Load model ───────────────────────────────────────────────────────────
    if not os.path.exists(RECOGNIZER_FILE):
        print("[recognize] ERROR: Trained model not found. Run 'Train Model' first.")
        return

    recognizer = cv2.face.LBPHFaceRecognizer_create()
    recognizer.read(RECOGNIZER_FILE)

    try:
        label_map = load_label_map()
    except FileNotFoundError as e:
        print(f"[recognize] ERROR: {e}")
        return

    # ── Anti-spoofing ─────────────────────────────────────────────────────────
    antispoof_on = ANTISPOOF_ENABLED
    from src.anti_spoofing import get_liveness_detector
    liveness_detector = get_liveness_detector()

    # ── DB + Camera ───────────────────────────────────────────────────────────
    init_db()
    cascade = get_face_cascade()
    # DirectShow backend avoids Windows MSMF errors
    cap     = cv2.VideoCapture(0, cv2.CAP_DSHOW)

    if not cap.isOpened():
        print("[recognize] ERROR: Cannot open webcam.")
        return

    # Warm up camera sensor
    for _ in range(5):
        cap.read()

    # ── Session state ─────────────────────────────────────────────────────────
    session_marked : set[str]  = set()      # student_ids marked this session
    # frame_counter[label] → frames face has been continuously visible
    frame_counter  : dict[int, int] = {}
    status_messages: list[dict]     = []    # on-screen status messages

    print(f"\n[recognize] ✓ Started  |  Subject: {subject}")
    print("[recognize]   Press 'q' to quit  |  's' to toggle anti-spoofing\n")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # ── Anti-spoof: process full frame ──────────────────────────────────
        liveness_map: dict[int, object] = {}
        if antispoof_on:
            liveness_map = liveness_detector.process_frame(frame)

        gray  = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = detect_faces(gray, cascade)

        for face_idx, (x, y, w, h) in enumerate(faces):
            face_crop  = gray[y:y + h, x:x + w]
            processed  = preprocess_face(face_crop)

            label, confidence = recognizer.predict(processed)

            # ── Liveness gate ────────────────────────────────────────────────
            live_result = liveness_map.get(face_idx)
            is_live     = (not antispoof_on) or (live_result is not None and live_result.is_live)

            if confidence < CONFIDENCE_THRESHOLD:
                name, student_id = label_map[label]
                display_name     = name
                box_color        = (0, 200, 0) if is_live else (0, 140, 255)

                # ── 3-second hold rule ───────────────────────────────────────
                frame_counter[label] = frame_counter.get(label, 0) + 1
                hold_pct = min(100, int(frame_counter[label] / MIN_FRAMES_BEFORE_MARK * 100))

                # Show hold-progress bar inside top of box
                bar_x2 = x + max(1, int(w * hold_pct / 100))
                cv2.rectangle(frame, (x, y + h - 8), (x + w, y + h), (40, 40, 40), cv2.FILLED)
                cv2.rectangle(frame, (x, y + h - 8), (bar_x2, y + h), (0, 200, 100), cv2.FILLED)
                cv2.putText(frame, f"{hold_pct}%",
                            (x + w - 38, y + h - 1),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.38, (220, 220, 220), 1)

                # Mark attendance once threshold conditions are met
                if (frame_counter[label] >= MIN_FRAMES_BEFORE_MARK
                        and is_live
                        and student_id not in session_marked):
                    newly = mark_attendance(name, student_id, subject)
                    if newly:
                        append_to_csv(name, student_id, subject)
                    session_marked.add(student_id)
                    emoji = "✓" if newly else "—"
                    txt   = f"{emoji} Marked: {name}" if newly else f"Already Marked: {name}"
                    col   = (0, 220, 0) if newly else (255, 180, 0)
                    status_messages.append({"text": txt, "colour": col,
                                            "frames_left": STATUS_DISPLAY_FRAMES})
                    print(f"[recognize] {txt}")
                    frame_counter[label] = 0   # reset counter post-mark

            else:
                display_name = "Unknown"
                box_color    = (0, 0, 200)
                label        = -1
                confidence   = 0.0

            # ── Draw bounding box ─────────────────────────────────────────────
            _draw_rounded_rect(frame, (x, y), (x + w, y + h), box_color, radius=8)

            # Name tag
            tag_h = 26
            cv2.rectangle(frame, (x, max(y - tag_h, 0)), (x + w, y),
                          box_color, cv2.FILLED)
            cv2.putText(frame, display_name, (x + 4, y - 7),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.58, (255, 255, 255), 1)

            # Confidence badge
            _confidence_bar(frame, x, y + h + 2, w, confidence, CONFIDENCE_THRESHOLD)
            cv2.putText(frame, f"conf:{confidence:.1f}",
                        (x + w - 72, y - 9),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.38, (200, 200, 200), 1)

            # ── Liveness label ─────────────────────────────────────────────────
            if antispoof_on and live_result is not None:
                cv2.putText(frame, live_result.message,
                            (x, y + h + 18),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                            live_result.colour, 1)

        # Reset frame counters for faces that disappeared
        visible_labels = set()
        for _, (x, y, w, h) in enumerate(faces):
            proc = preprocess_face(gray[y:y + h, x:x + w])
            lbl, conf = recognizer.predict(proc)
            if conf < CONFIDENCE_THRESHOLD:
                visible_labels.add(lbl)
        for lbl in list(frame_counter.keys()):
            if lbl not in visible_labels:
                frame_counter[lbl] = max(0, frame_counter[lbl] - 3)  # decay

        # ── Status messages overlay ──────────────────────────────────────────
        y_off = 65
        remaining = []
        for msg in status_messages:
            if msg["frames_left"] > 0:
                cv2.putText(frame, msg["text"], (12, y_off),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.72, msg["colour"], 2)
                y_off += 32
                msg["frames_left"] -= 1
                remaining.append(msg)
        status_messages[:] = remaining

        # ── HUD bar ──────────────────────────────────────────────────────────
        hud_h = 44
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (frame.shape[1], hud_h), (20, 20, 40), cv2.FILLED)
        cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)

        spoof_txt = "Anti-Spoof: ON 🛡" if antispoof_on else "Anti-Spoof: OFF"
        spoof_col = (0, 200, 100) if antispoof_on else (100, 100, 100)
        cv2.putText(frame,
                    f"Subject: {subject}  |  Marked: {len(session_marked)}  |  {spoof_txt}  |  q=quit  s=toggle-spoof",
                    (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (200, 230, 255), 1)

        cv2.imshow("Smart Attendance System – v2", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        elif key == ord("s"):
            antispoof_on = not antispoof_on
            liveness_detector.reset()
            print(f"[recognize] Anti-spoofing {'ENABLED' if antispoof_on else 'DISABLED'}")

    cap.release()
    cv2.destroyAllWindows()
    print(f"\n[recognize] Session ended — {len(session_marked)} student(s) marked for '{subject}'.")


# ── CLI entry ─────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Smart Attendance Recognition")
    parser.add_argument("--subject", type=str, default="General",
                        help="Subject/session name for this attendance run")
    args = parser.parse_args()
    run_recognition(subject=args.subject)
