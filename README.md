# 🎓 Smart Attendance System v2

> An automated, real-time face recognition attendance system with anti-spoofing, a Tkinter desktop GUI, and a Streamlit web dashboard — built with Python, OpenCV, MediaPipe, and SQLite.

![Python](https://img.shields.io/badge/Python-3.8%2B-blue)
![OpenCV](https://img.shields.io/badge/OpenCV-4.13-green)
![MediaPipe](https://img.shields.io/badge/MediaPipe-0.10%2B-orange)
![Streamlit](https://img.shields.io/badge/Streamlit-1.30%2B-red)
![SQLite](https://img.shields.io/badge/Database-SQLite-lightgrey)
![License](https://img.shields.io/badge/License-MIT-yellow)

---

## 📋 Table of Contents

- [Overview](#overview)
- [Features](#features)
- [Project Structure](#project-structure)
- [Installation](#installation)
- [Quick Start](#quick-start)
- [How to Use](#how-to-use)
- [Sample Output](#sample-output)
- [Future Improvements](#future-improvements)

---

## Overview

The **Smart Attendance System v2** uses your webcam to detect and recognize student faces in real time. When a registered face is held in frame for 3 continuous seconds **and** passes a liveness (blink) check, attendance is automatically logged to an SQLite database and CSV file — no manual roll calls, no proxy attendance.

---

## ✨ Features

| Feature | Description |
|---|---|
| **Face Detection** | Haar Cascade (OpenCV) — DirectShow backend, Windows-compatible |
| **Face Recognition** | LBPH algorithm — fast, offline, no GPU required |
| **🛡 Anti-Spoofing** | EAR blink detection via MediaPipe — rejects photo/screen attacks |
| **⏱ 3-Second Hold Rule** | Animated progress bar; marks only after sustained face presence |
| **📊 Confidence Bar** | Visual LBPH distance bar under each detected face |
| **🏫 Session / Subject** | Attendance logged per subject; multiple sessions per day |
| **Dual Storage** | SQLite database + CSV log |
| **🖥 Desktop GUI** | 3-tab Tkinter app — Live Feed / Dashboard Charts / Records |
| **🌐 Streamlit Web App** | 5-page web dashboard with charts, filters, CSV download |
| **📈 Analytics** | Daily bar, trend line, leaderboard, pie — Matplotlib dark theme |
| **📥 Excel Export** | Multi-sheet `.xlsx` with per-date tabs + summary |
| **Multi-Face** | All faces in frame detected and recognised simultaneously |
| **Low-Light Handling** | Histogram equalization preprocessing |
| **Unknown Handling** | Unrecognised faces labelled "Unknown" |

---

## 🗂️ Project Structure

```
CV project/
│
├── main.py                    # CLI entry point (9-option menu)
├── app_streamlit.py           # Streamlit web dashboard
├── requirements.txt
│
├── src/
│   ├── utils.py               # Path constants, preprocessing, helpers
│   ├── database.py            # SQLite CRUD (subject-aware)
│   ├── capture_faces.py       # Webcam face capture for new students
│   ├── train_model.py         # LBPH model training
│   ├── recognize_and_mark.py  # Real-time recognition + attendance
│   ├── anti_spoofing.py       # MediaPipe EAR blink liveness detector
│   ├── dashboard.py           # Matplotlib chart generators
│   ├── analytics.py           # Console reports + Excel export
│   └── gui.py                 # Tkinter GUI (3 tabs)
│
├── data/                      # Student face images (auto-created)
│   └── {Name}_{ID}/
│
├── models/                    # Trained model (auto-created)
│   ├── face_recognizer.yml
│   ├── labels.pkl
│   └── face_landmarker.task   # MediaPipe model (auto-downloaded)
│
├── attendance/                # Logs (auto-created)
│   ├── attendance.db
│   ├── attendance.csv
│   └── attendance.xlsx
│
└── report/
    └── project_report.md
```

---

## 🔧 Installation

### Prerequisites
- Python 3.8+
- A working webcam

### Step 1 – Navigate to project folder

```bash
cd "D:\CV project"
```

### Step 2 – Install dependencies

```bash
pip install -r requirements.txt
```

> **Note:** If you already have `opencv-python` installed, uninstall it first:
> ```bash
> pip uninstall opencv-python
> pip install opencv-contrib-python
> ```

---

## 🚀 Quick Start

```bash
python main.py
```

```
╔══════════════════════════════════════════════════════╗
║       🎓  SMART ATTENDANCE SYSTEM  v2              ║
╠══════════════════════════════════════════════════════╣
║  1. Add New Student  (Capture Faces)               ║
║  2. Train Recognition Model                        ║
║  3. Start Real-Time Attendance  (OpenCV window)    ║
║  4. Launch Desktop GUI  (Tkinter)                  ║
║  5. Launch Web Dashboard  (Streamlit)              ║
║  6. View Analytics  (Console)                      ║
║  7. Export Attendance to Excel                     ║
║  8. Save Dashboard Charts  (PNG)                   ║
║  9. Exit                                           ║
╚══════════════════════════════════════════════════════╝
```

---

## 📖 How to Use

### Step 1 — Register a Student (Menu → 1)

```
Enter student name: Alice Johnson
Enter student ID  : S001
```
A webcam window opens. Look at the camera — 50 face images are captured to `data/Alice_Johnson_S001/`.

### Step 2 — Train the Model (Menu → 2)

Trains the LBPH recognizer on all students in `data/` and saves to `models/`.

### Step 3 — Mark Attendance

**Option A – OpenCV Window (Menu → 3)**

```bash
# Prompts for subject name, then opens a camera window
# Press 'q' to quit  |  's' to toggle anti-spoofing
```

- Face must be held in frame for **~3 seconds** (progress bar shown)
- Must **blink at least 2 times** to pass the liveness check
- Status overlay shows `✓ Marked Present` or `Already Marked`

**Option B – Desktop GUI (Menu → 4)**

3-tab Tkinter window:
- **Live Feed** — Subject selector, anti-spoofing toggle, recognition controls
- **Dashboard** — 4 embedded Matplotlib charts (click "Refresh Charts")
- **Records** — Today's attendance table

**Option C – Web Dashboard (Menu → 5)**

```
Streamlit app → http://localhost:8501
```

5 pages: Dashboard · Attendance Log · By Session · Add Student · About

### Step 4 — Export & Analyse

| Option | Output |
|---|---|
| Menu → 6 | Console daily summary |
| Menu → 7 | `attendance/attendance.xlsx` (multi-sheet) |
| Menu → 8 | PNG chart images in `attendance/` |

---

## 📊 Sample Output

### Recognition Window Overlays
```
[Student Name]  conf:34.2          ← name tag + confidence
████████░░  80%                    ← 3-sec hold progress bar
LIVE ✓  Blinks: 2                  ← anti-spoofing status
✓ Marked: Alice Johnson  09:01:45  ← status message
```

### Console — Daily Summary
```
========================================
   ATTENDANCE DAILY SUMMARY
========================================
Date          Students Present
----------------------------------------
2026-04-03              12
2026-04-02               9
========================================
Total records: 21
```

### CSV Format
| Name | Student ID | Date | Time | Subject |
|---|---|---|---|---|
| Alice Johnson | S001 | 2026-04-03 | 09:01:45 | Mathematics |

---

## ⚙️ Configuration

Key constants in `src/recognize_and_mark.py`:

| Constant | Default | Description |
|---|---|---|
| `CONFIDENCE_THRESHOLD` | `80.0` | Max LBPH distance to accept recognition |
| `MIN_FRAMES_BEFORE_MARK` | `90` | Frames before marking (~3 sec at 30fps) |
| `ANTISPOOF_ENABLED` | `True` | Enable/disable blink liveness check |

Key constants in `src/anti_spoofing.py`:

| Constant | Default | Description |
|---|---|---|
| `EAR_BLINK_THRESHOLD` | `0.22` | Eye Aspect Ratio below = closed |
| `MIN_BLINKS_FOR_LIVE` | `2` | Blinks needed to pass liveness |

---

## 🔮 Future Improvements

- [ ] Deep learning face recognition (FaceNet / ArcFace) for higher accuracy
- [ ] Anti-spoofing with depth estimation (Intel RealSense)
- [ ] FastAPI REST backend + React/Next.js frontend
- [ ] Multi-camera support for large lecture halls
- [ ] SMS / email alerts for absentees
- [ ] Cloud sync (Firebase / AWS S3)
- [ ] Face mask detection
- [ ] Mobile companion app

---

## 🛠️ Tech Stack

| Technology | Purpose |
|---|---|
| Python 3.8+ | Core language |
| OpenCV (`opencv-contrib-python`) | Face detection + LBPH recognition |
| MediaPipe 0.10+ | Face mesh + EAR blink liveness detection |
| SQLite3 | Attendance database |
| Pandas | Data manipulation |
| Matplotlib | Chart generation (dark theme) |
| Streamlit | Web dashboard |
| Tkinter + Pillow | Desktop GUI |
| openpyxl | Excel export |
| NumPy | Numerical ops |

---

## 📄 License

MIT © 2026 – Smart Attendance System v2
