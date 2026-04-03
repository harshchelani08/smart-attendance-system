"""
gui.py – Enhanced Tkinter GUI for Smart Attendance System v2.

Tabs:
  1. 📷 Live Feed   – webcam recognition with all v2 features
  2. 📊 Dashboard   – embedded Matplotlib charts (refreshable)
  3. 📋 Records     – today's attendance table

New features:
  - Subject/session selector in Live Feed tab
  - Dashboard tab with 4 charts (auto-refresh)
  - Anti-spoofing status indicator
  - Dark theme throughout
"""

import os
import threading
import tkinter as tk
from tkinter import ttk, messagebox, simpledialog
from PIL import Image, ImageTk
import cv2
import numpy as np

from src.utils import (
    get_face_cascade,
    detect_faces,
    preprocess_face,
    load_label_map,
    RECOGNIZER_FILE,
    get_date,
    get_time,
    ensure_dirs,
)
from src.database  import init_db, mark_attendance, get_today_records, get_all_subjects
from src.recognize_and_mark import append_to_csv, CONFIDENCE_THRESHOLD

# ── Colour palette ──────────────────────────────────────────────────────────
BG_DARK   = "#1a1a2e"
BG_CARD   = "#16213e"
BG_ACCENT = "#0f3460"
FG_MAIN   = "#e0e0e0"
FG_GREEN  = "#00d084"
FG_YELLOW = "#f4c430"
FG_RED    = "#ff4c4c"
FG_BLUE   = "#7ec8e3"
BTN_BG    = "#0f3460"
BTN_HOVER = "#1a5276"

FONT_TITLE  = ("Segoe UI", 15, "bold")
FONT_NORMAL = ("Segoe UI", 10)
FONT_BOLD   = ("Segoe UI", 10, "bold")
FONT_MONO   = ("Consolas", 9)
FONT_SM     = ("Segoe UI", 9)


# ============================================================================
class AttendanceApp(tk.Tk):

    def __init__(self):
        super().__init__()
        ensure_dirs()
        init_db()

        self.title("Smart Attendance System v2")
        self.configure(bg=BG_DARK)
        self.resizable(True, True)
        self.geometry("1180x720")
        self.minsize(950, 620)

        # ── State ──
        self.cap               : cv2.VideoCapture | None = None
        self.recognizer        = None
        self.label_map         : dict = {}
        self.cascade           = get_face_cascade()
        self.session_marked    : set  = set()
        self.frame_counter     : dict = {}
        self.running           : bool = False
        self._after_id         : str | None = None
        self._antispoof_on     : bool = True
        self._liveness_detector       = None
        self._current_subject  : str  = "General"

        self._build_ui()
        self._load_model_silent()
        self._refresh_table()

        self.protocol("WM_DELETE_WINDOW", self._on_close)

    # ── UI ───────────────────────────────────────────────────────────────────

    def _build_ui(self):
        # Title bar
        title_bar = tk.Frame(self, bg=BG_ACCENT, pady=8)
        title_bar.pack(fill="x")
        tk.Label(title_bar, text="🎓  Smart Attendance System  v2",
                 font=FONT_TITLE, bg=BG_ACCENT, fg=FG_MAIN).pack(side="left", padx=16)
        self.date_label = tk.Label(title_bar, text=f"📅  {get_date()}",
                                   font=FONT_NORMAL, bg=BG_ACCENT, fg=FG_YELLOW)
        self.date_label.pack(side="right", padx=16)

        # Notebook (tabs)
        style = ttk.Style()
        style.theme_use("clam")
        style.configure("TNotebook", background=BG_DARK, tabmargins=[2, 5, 2, 0])
        style.configure("TNotebook.Tab", background=BG_CARD, foreground=FG_MAIN,
                        font=FONT_BOLD, padding=[14, 6])
        style.map("TNotebook.Tab",
                  background=[("selected", BG_ACCENT)],
                  foreground=[("selected", FG_BLUE)])

        nb = ttk.Notebook(self)
        nb.pack(fill="both", expand=True, padx=8, pady=6)

        # Tab 1: Live Feed
        tab_live = tk.Frame(nb, bg=BG_DARK)
        nb.add(tab_live, text="📷  Live Feed")
        self._build_live_tab(tab_live)

        # Tab 2: Dashboard
        tab_dash = tk.Frame(nb, bg=BG_DARK)
        nb.add(tab_dash, text="📊  Dashboard")
        self._build_dashboard_tab(tab_dash)
        nb.bind("<<NotebookTabChanged>>", lambda e: self._on_tab_change(nb))

        # Tab 3: Records
        tab_rec = tk.Frame(nb, bg=BG_DARK)
        nb.add(tab_rec, text="📋  Records")
        self._build_records_tab(tab_rec)

    def _build_live_tab(self, parent):
        content = tk.Frame(parent, bg=BG_DARK)
        content.pack(fill="both", expand=True, padx=8, pady=6)

        # Left: video
        left = tk.Frame(content, bg=BG_CARD, bd=1)
        left.pack(side="left", fill="both", expand=True, padx=(0, 6))
        tk.Label(left, text="Live Camera Feed", font=FONT_BOLD,
                 bg=BG_CARD, fg=FG_BLUE).pack(pady=(6, 2))
        self.feed_label = tk.Label(left, bg="black")
        self.feed_label.pack(fill="both", expand=True, padx=6, pady=6)

        # Right: sidebar
        sidebar = tk.Frame(content, bg=BG_CARD, width=265)
        sidebar.pack(side="right", fill="y")
        sidebar.pack_propagate(False)

        tk.Label(sidebar, text="Controls", font=FONT_BOLD, bg=BG_CARD, fg=FG_MAIN).pack(pady=(12, 2))
        self.status_label = tk.Label(sidebar, text="● Stopped",
                                     font=FONT_BOLD, bg=BG_CARD, fg=FG_RED)
        self.status_label.pack()

        # Subject selector
        ttk.Separator(sidebar, orient="horizontal").pack(fill="x", padx=14, pady=8)
        tk.Label(sidebar, text="Subject / Session:", font=FONT_SM,
                 bg=BG_CARD, fg=FG_MAIN).pack(anchor="w", padx=14)
        self.subject_var = tk.StringVar(value="General")
        self.subject_combo = ttk.Combobox(sidebar, textvariable=self.subject_var,
                                          values=["General", "Mathematics", "Physics",
                                                  "Chemistry", "Computer Science", "English"],
                                          font=FONT_NORMAL, width=22)
        self.subject_combo.pack(padx=14, pady=4, fill="x")

        # Anti-spoofing toggle
        self.spoof_var = tk.BooleanVar(value=True)
        tk.Checkbutton(sidebar, text="🛡  Anti-Spoofing (EAR Blink)",
                       variable=self.spoof_var, bg=BG_CARD, fg=FG_GREEN,
                       selectcolor=BG_DARK, activebackground=BG_CARD,
                       font=FONT_SM, command=self._toggle_antispoof).pack(anchor="w", padx=14, pady=2)

        self.spoof_status = tk.Label(sidebar, text="Liveness: Waiting…",
                                     font=FONT_SM, bg=BG_CARD, fg=FG_YELLOW)
        self.spoof_status.pack(anchor="w", padx=14)

        ttk.Separator(sidebar, orient="horizontal").pack(fill="x", padx=14, pady=8)

        # Last detected
        self.last_student_var = tk.StringVar(value="—")
        tk.Label(sidebar, text="Last Detected:", font=FONT_SM,
                 bg=BG_CARD, fg=FG_MAIN).pack(anchor="w", padx=14)
        tk.Label(sidebar, textvariable=self.last_student_var, font=FONT_BOLD,
                 bg=BG_CARD, fg=FG_GREEN, wraplength=220).pack(anchor="w", padx=14)
        self.count_var = tk.StringVar(value="Session total: 0")
        tk.Label(sidebar, textvariable=self.count_var, font=FONT_SM,
                 bg=BG_CARD, fg=FG_YELLOW).pack(anchor="w", padx=14, pady=2)

        ttk.Separator(sidebar, orient="horizontal").pack(fill="x", padx=14, pady=8)

        btn_cfg = dict(bg=BTN_BG, fg=FG_MAIN, font=FONT_BOLD,
                       activebackground=BTN_HOVER, activeforeground=FG_MAIN,
                       relief="flat", pady=7, cursor="hand2", bd=0)

        self.start_btn = tk.Button(sidebar, text="▶  Start Recognition",
                                   command=self._start_recognition, **btn_cfg)
        self.start_btn.pack(fill="x", padx=12, pady=3)

        self.stop_btn = tk.Button(sidebar, text="■  Stop Recognition",
                                  command=self._stop_recognition,
                                  state="disabled", **btn_cfg)
        self.stop_btn.pack(fill="x", padx=12, pady=3)

        ttk.Separator(sidebar, orient="horizontal").pack(fill="x", padx=14, pady=8)

        tk.Button(sidebar, text="➕  Add New Student",
                  command=self._add_student_thread, **btn_cfg).pack(fill="x", padx=12, pady=3)
        tk.Button(sidebar, text="🔧  Train Model",
                  command=self._train_thread, **btn_cfg).pack(fill="x", padx=12, pady=3)
        tk.Button(sidebar, text="📥  Export Excel",
                  command=self._export_excel, **btn_cfg).pack(fill="x", padx=12, pady=3)

        # Log
        ttk.Separator(sidebar, orient="horizontal").pack(fill="x", padx=14, pady=6)
        tk.Label(sidebar, text="Activity Log", font=FONT_BOLD,
                 bg=BG_CARD, fg=FG_MAIN).pack(anchor="w", padx=14)
        self.log_text = tk.Text(sidebar, height=7, bg=BG_DARK, fg=FG_MAIN,
                                font=FONT_MONO, state="disabled", relief="flat", bd=0)
        self.log_text.pack(fill="x", padx=6, pady=4)

    def _build_dashboard_tab(self, parent):
        btn_frame = tk.Frame(parent, bg=BG_DARK)
        btn_frame.pack(fill="x", padx=10, pady=6)
        tk.Label(btn_frame, text="Attendance Charts", font=FONT_BOLD,
                 bg=BG_DARK, fg=FG_BLUE).pack(side="left")
        tk.Button(btn_frame, text="🔄 Refresh Charts",
                  command=self._load_charts,
                  bg=BTN_BG, fg=FG_MAIN, font=FONT_BOLD,
                  relief="flat", cursor="hand2", pady=4, bd=0,
                  activebackground=BTN_HOVER, activeforeground=FG_MAIN
                  ).pack(side="right", padx=6)

        # Canvas grid for 4 charts (2x2)
        self.chart_frame = tk.Frame(parent, bg=BG_DARK)
        self.chart_frame.pack(fill="both", expand=True, padx=8, pady=4)

        self.chart_labels = {}
        positions = [
            ("daily",       0, 0, "Daily Attendance (14 days)"),
            ("trend",       0, 1, "Attendance Trend"),
            ("leaderboard", 1, 0, "Student Leaderboard"),
            ("pie",         1, 1, "Attendance Share"),
        ]
        for key, row, col, title in positions:
            cell = tk.Frame(self.chart_frame, bg=BG_CARD, bd=1)
            cell.grid(row=row, column=col, padx=5, pady=5, sticky="nsew")
            tk.Label(cell, text=title, font=FONT_BOLD,
                     bg=BG_CARD, fg=FG_BLUE).pack(pady=(4, 0))
            lbl = tk.Label(cell, bg=BG_CARD, text="Click 'Refresh Charts'",
                           fg="#555577")
            lbl.pack(fill="both", expand=True, padx=4, pady=4)
            self.chart_labels[key] = lbl

        self.chart_frame.columnconfigure(0, weight=1, uniform="col")
        self.chart_frame.columnconfigure(1, weight=1, uniform="col")
        self.chart_frame.rowconfigure(0, weight=1, uniform="row")
        self.chart_frame.rowconfigure(1, weight=1, uniform="row")

    def _build_records_tab(self, parent):
        top = tk.Frame(parent, bg=BG_DARK)
        top.pack(fill="x", padx=10, pady=6)
        tk.Label(top, text=f"Today's Attendance ({get_date()})",
                 font=FONT_BOLD, bg=BG_DARK, fg=FG_BLUE).pack(side="left")
        tk.Button(top, text="🔄 Refresh",
                  command=self._refresh_table,
                  bg=BTN_BG, fg=FG_MAIN, font=FONT_BOLD,
                  relief="flat", cursor="hand2", pady=4, bd=0,
                  activebackground=BTN_HOVER, activeforeground=FG_MAIN
                  ).pack(side="right", padx=6)

        cols = ("Name", "Student ID", "Time", "Subject")
        style = ttk.Style()
        style.configure("Treeview",
                        background=BG_CARD, fieldbackground=BG_CARD,
                        foreground=FG_MAIN, rowheight=26, font=FONT_NORMAL)
        style.configure("Treeview.Heading", background=BG_ACCENT,
                        foreground=FG_MAIN, font=FONT_BOLD)
        style.map("Treeview", background=[("selected", BG_ACCENT)])

        tree_frame = tk.Frame(parent, bg=BG_DARK)
        tree_frame.pack(fill="both", expand=True, padx=10, pady=4)

        self.table = ttk.Treeview(tree_frame, columns=cols,
                                  show="headings", height=18)
        for col in cols:
            w = 200 if col == "Name" else 130
            self.table.heading(col, text=col)
            self.table.column(col, width=w, anchor="center")

        scroll = ttk.Scrollbar(tree_frame, orient="vertical",
                               command=self.table.yview)
        self.table.configure(yscrollcommand=scroll.set)
        self.table.pack(side="left", fill="both", expand=True)
        scroll.pack(side="right", fill="y")

    # ── Dashboard charts ──────────────────────────────────────────────────────

    def _load_charts(self):
        """Generate and embed the 4 charts in the dashboard tab (runs in thread)."""
        self._log("📊 Loading charts…")

        def _run():
            try:
                import matplotlib
                matplotlib.use("Agg")
                from matplotlib.backends.backend_agg import FigureCanvasAgg
                from src.dashboard import bar_daily, line_trend, bar_student_leaderboard, pie_student
                import io

                chart_map = {
                    "daily":       bar_daily(figsize=(5, 3)),
                    "trend":       line_trend(figsize=(5, 3)),
                    "leaderboard": bar_student_leaderboard(figsize=(5, 3)),
                    "pie":         pie_student(figsize=(5, 3)),
                }
                imgtk_map = {}
                for key, fig in chart_map.items():
                    canvas = FigureCanvasAgg(fig)
                    canvas.draw()
                    buf    = io.BytesIO()
                    fig.savefig(buf, format="png", dpi=95, bbox_inches="tight",
                                facecolor="#1a1a2e")
                    buf.seek(0)
                    pil_img = Image.open(buf).copy()
                    buf.close()
                    imgtk_map[key] = ImageTk.PhotoImage(pil_img)
                    import matplotlib.pyplot as plt
                    plt.close(fig)

                self.after(0, lambda m=imgtk_map: self._update_chart_labels(m))
            except Exception as e:
                self.after(0, lambda: self._log(f"⚠ Chart error: {e}"))

        threading.Thread(target=_run, daemon=True).start()

    def _update_chart_labels(self, imgtk_map: dict):
        for key, imgtk in imgtk_map.items():
            lbl = self.chart_labels[key]
            lbl.configure(image=imgtk, text="")
            lbl.image = imgtk   # keep reference
        self._log("✓ Charts refreshed.")

    def _on_tab_change(self, nb):
        """Auto-load charts when Dashboard tab is selected."""
        tab_text = nb.tab(nb.select(), "text")
        if "Dashboard" in tab_text:
            self._load_charts()

    # ── Model / Feed ──────────────────────────────────────────────────────────

    def _load_model_silent(self):
        if os.path.exists(RECOGNIZER_FILE):
            try:
                self.recognizer = cv2.face.LBPHFaceRecognizer_create()
                self.recognizer.read(RECOGNIZER_FILE)
                self.label_map  = load_label_map()
                self._log(f"✓ Model loaded – {len(self.label_map)} student(s)")
            except Exception as e:
                self._log(f"⚠ Could not load model: {e}")
        else:
            self._log("⚠ No trained model – train first.")

        # Load liveness detector
        try:
            from src.anti_spoofing import get_liveness_detector
            self._liveness_detector = get_liveness_detector()
            self._log("✓ Anti-spoofing (MediaPipe) ready.")
        except Exception:
            self._log("⚠ Anti-spoofing unavailable.")

    def _process_frame(self, frame: np.ndarray) -> np.ndarray:
        from src.recognize_and_mark import MIN_FRAMES_BEFORE_MARK, _draw_rounded_rect, _confidence_bar
        gray  = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = detect_faces(gray, self.cascade)

        # Liveness check (whole frame)
        liveness_map = {}
        if self._antispoof_on and self._liveness_detector:
            liveness_map = self._liveness_detector.process_frame(frame)

        for face_idx, (x, y, w, h) in enumerate(faces):
            face_crop    = gray[y:y + h, x:x + w]
            processed    = preprocess_face(face_crop)
            display_name = "Unknown"
            box_color    = (0, 0, 200)

            live_result = liveness_map.get(face_idx)
            is_live     = (not self._antispoof_on) or (live_result is not None and live_result.is_live)

            if self.recognizer and self.label_map:
                label, confidence = self.recognizer.predict(processed)
                if confidence < CONFIDENCE_THRESHOLD:
                    name, student_id = self.label_map[label]
                    display_name     = f"{name}"
                    box_color        = (0, 200, 0) if is_live else (0, 140, 255)

                    self.frame_counter[label] = self.frame_counter.get(label, 0) + 1
                    hold_pct = min(100, int(self.frame_counter[label] / MIN_FRAMES_BEFORE_MARK * 100))

                    # Progress bar at bottom of box
                    bx2 = x + max(1, int(w * hold_pct / 100))
                    cv2.rectangle(frame, (x, y + h - 8), (x + w, y + h), (40, 40, 40), cv2.FILLED)
                    cv2.rectangle(frame, (x, y + h - 8), (bx2, y + h), (0, 200, 100), cv2.FILLED)

                    if (self.frame_counter[label] >= MIN_FRAMES_BEFORE_MARK
                            and is_live
                            and student_id not in self.session_marked):
                        newly = mark_attendance(name, student_id, self._current_subject)
                        if newly:
                            append_to_csv(name, student_id, self._current_subject)
                        self.session_marked.add(student_id)
                        self.frame_counter[label] = 0
                        self.after(0, lambda n=name, s=student_id: self._on_marked(n, s))

                    _confidence_bar(frame, x, y + h + 2, w, confidence, CONFIDENCE_THRESHOLD)

            _draw_rounded_rect(frame, (x, y), (x + w, y + h), box_color, 8)
            cv2.rectangle(frame, (x, max(y - 26, 0)), (x + w, y), box_color, cv2.FILLED)
            cv2.putText(frame, display_name, (x + 4, y - 7),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)

            if self._antispoof_on and live_result:
                cv2.putText(frame, live_result.message, (x, y + h + 18),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.4, live_result.colour, 1)
                self.after(0, lambda m=live_result.message: self.spoof_status.configure(text=f"Liveness: {m}"))

        return frame

    def _update_feed(self):
        if not self.running or self.cap is None:
            return

        ret, frame = self.cap.read()
        if ret:
            frame = self._process_frame(frame)
            rgb   = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            img   = Image.fromarray(rgb)
            lw    = self.feed_label.winfo_width()  or 640
            lh    = self.feed_label.winfo_height() or 440
            img.thumbnail((lw, lh), Image.LANCZOS)
            imgtk = ImageTk.PhotoImage(image=img)
            self.feed_label.imgtk = imgtk
            self.feed_label.configure(image=imgtk)

        self._after_id = self.after(28, self._update_feed)

    # ── Callbacks ─────────────────────────────────────────────────────────────

    def _on_marked(self, name: str, student_id: str):
        self.last_student_var.set(f"{name}\n{student_id}")
        self.count_var.set(f"Session total: {len(self.session_marked)}")
        self._log(f"✓ Marked: {name} ({student_id}) – {get_time()}")
        self._refresh_table()

    def _toggle_antispoof(self):
        self._antispoof_on = self.spoof_var.get()
        label = "ON 🛡" if self._antispoof_on else "OFF"
        self._log(f"Anti-spoofing: {label}")
        if self._liveness_detector:
            self._liveness_detector.reset()

    def _start_recognition(self):
        if self.recognizer is None:
            messagebox.showwarning("No Model", "Please train the model first.")
            return
        self._current_subject = self.subject_var.get() or "General"
        self.cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
        if not self.cap.isOpened():
            messagebox.showerror("Camera Error", "Cannot open webcam.")
            return
        for _ in range(5):
            self.cap.read()

        self.running = True
        self.session_marked.clear()
        self.frame_counter.clear()
        if self._liveness_detector:
            self._liveness_detector.reset()

        self.status_label.config(text="● Running", fg=FG_GREEN)
        self.start_btn.config(state="disabled")
        self.stop_btn.config(state="normal")
        self._log(f"▶ Started – Subject: {self._current_subject}")
        self._update_feed()

    def _stop_recognition(self):
        self.running = False
        if self._after_id:
            self.after_cancel(self._after_id)
        if self.cap:
            self.cap.release()
            self.cap = None
        self.feed_label.configure(image="", bg="black")
        self.status_label.config(text="● Stopped", fg=FG_RED)
        self.spoof_status.configure(text="Liveness: Waiting…")
        self.start_btn.config(state="normal")
        self.stop_btn.config(state="disabled")
        self._log(f"■ Stopped – {len(self.session_marked)} marked.")
        self._refresh_table()

    def _add_student_thread(self):
        if self.running:
            messagebox.showinfo("Info", "Stop recognition before adding a student.")
            return
        name = simpledialog.askstring("New Student", "Student name:", parent=self)
        if not name:
            return
        sid = simpledialog.askstring("New Student", "Student ID:", parent=self)
        if not sid:
            return
        self._log(f"📷 Capturing for {name} ({sid})…")

        def _run():
            from src.capture_faces import capture_faces
            capture_faces(name=name, student_id=sid)
            self.after(0, lambda: self._log(f"✓ Capture done for {name}."))

        threading.Thread(target=_run, daemon=True).start()

    def _train_thread(self):
        self._log("🔧 Training model…")

        def _run():
            from src.train_model import train_model
            train_model()
            self.after(0, self._on_train_done)

        threading.Thread(target=_run, daemon=True).start()

    def _on_train_done(self):
        self._load_model_silent()
        self._log("✓ Training complete.")
        messagebox.showinfo("Training Done", "Model trained successfully!")

    def _export_excel(self):
        from src.analytics import export_to_excel
        try:
            path = export_to_excel()
            self._log(f"✓ Excel → {path}")
            messagebox.showinfo("Exported", f"Saved:\n{path}")
        except Exception as e:
            messagebox.showerror("Export Error", str(e))

    def _refresh_table(self):
        for row in self.table.get_children():
            self.table.delete(row)
        for r in get_today_records():
            self.table.insert("", "end", values=(
                r["name"], r["student_id"], r["time"],
                r.get("subject", "General")
            ))

    def _log(self, message: str):
        self.log_text.configure(state="normal")
        self.log_text.insert("end", f"[{get_time()}] {message}\n")
        self.log_text.see("end")
        self.log_text.configure(state="disabled")

    def _on_close(self):
        self._stop_recognition()
        self.destroy()


def launch_gui():
    app = AttendanceApp()
    app.mainloop()


if __name__ == "__main__":
    launch_gui()
