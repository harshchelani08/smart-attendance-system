"""
main.py – Smart Attendance System v2 entry point.

Menu:
  1. Add New Student
  2. Train Model
  3. Start Attendance (CLI / OpenCV window)
  4. Launch GUI (Tkinter – 3 tabs: Feed, Dashboard, Records)
  5. Launch Streamlit Web App
  6. View Analytics (Console)
  7. Export to Excel
  8. Save Dashboard Charts (PNG)
  9. Exit
"""

import sys
import os
import subprocess

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.utils import ensure_dirs

MENU = """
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
"""


def run_menu() -> None:
    ensure_dirs()

    while True:
        print(MENU)
        choice = input("  Enter choice [1-9]: ").strip()

        if choice == "1":
            from src.capture_faces import capture_faces
            capture_faces()

        elif choice == "2":
            from src.train_model import train_model
            train_model()

        elif choice == "3":
            from src.database import init_db
            init_db()
            subject = input("  Enter subject/session name [General]: ").strip() or "General"
            from src.recognize_and_mark import run_recognition
            run_recognition(subject=subject)

        elif choice == "4":
            try:
                from src.gui import launch_gui
                launch_gui()
            except ImportError as e:
                print(f"\n[main] GUI Error: {e}")
                print("       pip install Pillow mediapipe matplotlib")

        elif choice == "5":
            print("\n[main] Launching Streamlit Web App…")
            print("       Open http://localhost:8501 in your browser.")
            print("       Press Ctrl+C to stop.\n")
            subprocess.run(
                [sys.executable, "-m", "streamlit", "run",
                 os.path.join(PROJECT_ROOT, "app_streamlit.py")],
                check=False
            )

        elif choice == "6":
            from src.database import init_db
            init_db()
            from src.analytics import today_summary, daily_summary
            today_summary()
            daily_summary()

        elif choice == "7":
            from src.database import init_db
            init_db()
            from src.analytics import export_to_excel
            export_to_excel()

        elif choice == "8":
            from src.database import init_db
            init_db()
            from src.dashboard import save_all_charts
            save_all_charts()

        elif choice == "9":
            print("\n  Goodbye! 👋\n")
            sys.exit(0)

        else:
            print("\n  ⚠  Invalid choice. Enter 1–9.")

        input("\n  Press Enter to return to menu…")


if __name__ == "__main__":
    run_menu()
