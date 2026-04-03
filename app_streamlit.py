"""
app_streamlit.py – Streamlit Web Dashboard for Smart Attendance System.

Pages:
  📊 Dashboard    – Charts: daily bar, trend, leaderboard, pie
  📋 Attendance   – Filterable attendance log table
  📅 Sessions     – Per-subject breakdown
  ➕ Add Student  – Step-by-step instructions (capture must run in terminal)
  ⚙  Settings     – Confidence threshold, anti-spoofing toggle info

Run:
    streamlit run app_streamlit.py
"""

import os
import sys

# Ensure project root is in path (for src.* imports)
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt

from src.database import (
    init_db, get_all_records, get_today_records,
    get_all_dates, get_all_subjects, get_records_by_date,
)
from src.utils import get_date
from src.dashboard import bar_daily, pie_student, line_trend, bar_student_leaderboard
from src.analytics import export_to_excel


# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Smart Attendance System",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown(
    """
    <style>
    /* Main background */
    .stApp { background-color: #0f0f1a; color: #e0e0e0; }
    /* Sidebar */
    [data-testid="stSidebar"] { background-color: #16213e; }
    /* Metrics */
    [data-testid="metric-container"] {
        background-color: #1a2a50;
        padding: 12px 18px;
        border-radius: 10px;
        border-left: 4px solid #4e79a7;
    }
    /* Headers */
    h1, h2, h3 { color: #7ec8e3; }
    /* Divider */
    hr { border-color: #2a2a4a; }
    /* DataFrame */
    .stDataFrame { border-radius: 10px; overflow: hidden; }
    /* Button */
    .stButton > button {
        background-color: #0f3460;
        color: white;
        border: none;
        border-radius: 8px;
        padding: 8px 20px;
    }
    .stButton > button:hover { background-color: #1a5276; }
    </style>
    """,
    unsafe_allow_html=True,
)


# ── Init DB ───────────────────────────────────────────────────────────────────
init_db()


# ── Sidebar Navigation ────────────────────────────────────────────────────────
st.sidebar.image(
    "https://img.icons8.com/fluency/96/graduation-cap.png",
    width=80,
)
st.sidebar.title("🎓 Smart Attendance")
st.sidebar.markdown("---")

page = st.sidebar.radio(
    "Navigate",
    ["📊 Dashboard", "📋 Attendance Log", "📅 By Session", "➕ Add Student", "⚙ About"],
    index=0,
)

st.sidebar.markdown("---")
st.sidebar.markdown(f"**Today:** {get_date()}")
all_records = get_all_records()
st.sidebar.metric("Total Records", len(all_records))
today_cnt = len(get_today_records())
st.sidebar.metric("Present Today", today_cnt)


# ── Helper ────────────────────────────────────────────────────────────────────
def _records_to_df(records: list[dict]) -> pd.DataFrame:
    if not records:
        return pd.DataFrame(
            columns=["Name", "Student ID", "Date", "Time", "Subject"]
        )
    df = pd.DataFrame(records)
    col_map = {"name": "Name", "student_id": "Student ID",
               "date": "Date", "time": "Time", "subject": "Subject"}
    return df.rename(columns=col_map)[list(col_map.values())]


def _show_chart(fig):
    """Display a matplotlib Figure in Streamlit."""
    st.pyplot(fig, width="stretch")
    plt.close(fig)


# ============================================================================
# PAGE: Dashboard
# ============================================================================
if page == "📊 Dashboard":
    st.title("📊 Attendance Dashboard")
    st.markdown("Real-time overview of attendance across all dates and students.")

    # ── KPI row ──────────────────────────────────────────────────────────────
    total_students = len(set(r["student_id"] for r in all_records))
    total_dates    = len(set(r["date"] for r in all_records))
    subjects_set   = len(set(r.get("subject", "General") for r in all_records))

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("📅 Today's Attendance", today_cnt)
    c2.metric("👥 Unique Students",    total_students)
    c3.metric("📆 Days Recorded",      total_dates)
    c4.metric("📚 Subjects",           subjects_set)

    st.markdown("---")

    # ── Charts row 1 ─────────────────────────────────────────────────────────
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Daily Attendance (Last 14 Days)")
        _show_chart(bar_daily(n_days=14, figsize=(7, 4)))
    with col2:
        st.subheader("Attendance Trend")
        _show_chart(line_trend(figsize=(7, 4)))

    # ── Charts row 2 ─────────────────────────────────────────────────────────
    col3, col4 = st.columns(2)
    with col3:
        st.subheader("Student Leaderboard")
        _show_chart(bar_student_leaderboard(top_n=8, figsize=(7, 4)))
    with col4:
        st.subheader("Attendance Share")
        _show_chart(pie_student(top_n=8, figsize=(7, 4)))

    st.markdown("---")

    # ── Today's attendance quick table ────────────────────────────────────────
    st.subheader(f"✅ Today's Attendance ({get_date()})")
    today_df = _records_to_df(get_today_records())
    if today_df.empty:
        st.info("No attendance marked today yet. Start the recognition system.")
    else:
        st.dataframe(today_df, width="stretch", hide_index=True)

    # ── Export button ─────────────────────────────────────────────────────────
    st.markdown("---")
    if st.button("📥 Export to Excel"):
        path = export_to_excel()
        st.success(f"✓ Excel saved → `{path}`")


# ============================================================================
# PAGE: Attendance Log
# ============================================================================
elif page == "📋 Attendance Log":
    st.title("📋 Attendance Log")

    df = _records_to_df(all_records)
    if df.empty:
        st.warning("No attendance records found. Start the system and mark some attendance first.")
        st.stop()

    # ── Filters ───────────────────────────────────────────────────────────────
    st.subheader("🔍 Filters")
    f1, f2, f3 = st.columns(3)

    all_dates_list    = ["All"] + get_all_dates()
    all_subjects_list = ["All"] + get_all_subjects()
    all_names_list    = ["All"] + sorted(df["Name"].unique().tolist())

    sel_date    = f1.selectbox("Date",    all_dates_list)
    sel_subject = f2.selectbox("Subject", all_subjects_list)
    sel_name    = f3.selectbox("Student", all_names_list)

    filtered = df.copy()
    if sel_date    != "All": filtered = filtered[filtered["Date"]    == sel_date]
    if sel_subject != "All": filtered = filtered[filtered["Subject"] == sel_subject]
    if sel_name    != "All": filtered = filtered[filtered["Name"]    == sel_name]

    st.markdown(f"**{len(filtered)} record(s) found**")
    st.dataframe(filtered, width="stretch", hide_index=True)

    # ── Download CSV ──────────────────────────────────────────────────────────
    csv_bytes = filtered.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="📥 Download CSV",
        data=csv_bytes,
        file_name="filtered_attendance.csv",
        mime="text/csv",
    )


# ============================================================================
# PAGE: By Session
# ============================================================================
elif page == "📅 By Session":
    st.title("📅 Session / Subject Breakdown")

    df = _records_to_df(all_records)
    if df.empty:
        st.info("No records yet.")
        st.stop()

    subjects = get_all_subjects()
    sel_sub  = st.selectbox("Select Subject", subjects)

    sub_records = [r for r in all_records if r.get("subject", "General") == sel_sub]
    sub_df      = _records_to_df(sub_records)

    col1, col2 = st.columns(2)
    col1.metric("Total Records", len(sub_df))
    col2.metric("Unique Students", sub_df["Student ID"].nunique() if not sub_df.empty else 0)

    if not sub_df.empty:
        # Per-date bar chart for this subject
        date_counts = sub_df.groupby("Date").size().reset_index(name="Count")
        fig, ax = plt.subplots(figsize=(8, 3))
        ax.bar(date_counts["Date"], date_counts["Count"],
               color="#4e79a7", alpha=0.85)
        ax.set_title(f'Daily Attendance – {sel_sub}', color="#e0e0e0")
        ax.set_facecolor("#16213e")
        fig.patch.set_facecolor("#1a1a2e")
        ax.tick_params(colors="#e0e0e0")
        plt.xticks(rotation=30, ha="right", color="#e0e0e0")
        st.pyplot(fig, width="stretch")
        plt.close(fig)

        st.dataframe(sub_df, width="stretch", hide_index=True)


# ============================================================================
# PAGE: Add Student
# ============================================================================
elif page == "➕ Add Student":
    st.title("➕ Add New Student")
    st.info(
        "**Note:** Face capture requires a webcam and must be done from the terminal "
        "or the desktop GUI. Use the steps below."
    )

    st.subheader("📋 Step-by-Step Guide")

    st.markdown("""
    **Step 1 – Open a terminal** in the project folder:
    ```
    cd "D:\\CV project"
    ```

    **Step 2 – Run the capture script:**
    ```
    python main.py
    ```
    Then choose **Option 1** from the menu.

    **Step 3 – Enter student details:**
    - Name (e.g., `Alice Johnson`)
    - ID (e.g., `S001`)

    **Step 4 – Look at the camera.**
    50 face images will be auto-captured.

    **Step 5 – Train the model:**
    Choose **Option 2** from the main menu.

    **Step 6 – Done!**
    The new student will be recognised from the next session.
    """)

    st.subheader("📁 Registered Students")
    from src.utils import DATA_DIR
    if os.path.exists(DATA_DIR):
        students = [d for d in os.listdir(DATA_DIR)
                    if os.path.isdir(os.path.join(DATA_DIR, d))]
        if students:
            rows = []
            for s in sorted(students):
                parts = s.rsplit("_", 1)
                name  = parts[0].replace("_", " ") if len(parts) == 2 else s
                sid   = parts[1] if len(parts) == 2 else "—"
                img_count = len([f for f in os.listdir(os.path.join(DATA_DIR, s))
                                 if f.lower().endswith((".jpg", ".png"))])
                rows.append({"Name": name, "ID": sid, "Images": img_count})
            st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
        else:
            st.warning("No students registered yet.")
    else:
        st.warning("Data directory not found.")


# ============================================================================
# PAGE: About
# ============================================================================
elif page == "⚙ About":
    st.title("⚙ About This System")
    st.markdown("""
    ## 🎓 Smart Attendance System v2

    An automated, real-time face recognition attendance system.

    ### Features
    | Feature | Status |
    |---|---|
    | Face Detection (Haar Cascade) | ✅ Active |
    | LBPH Face Recognition | ✅ Active |
    | Anti-Spoofing (EAR Blink) | ✅ Active |
    | 3-Second Hold Rule | ✅ Active |
    | Session / Subject Support | ✅ Active |
    | SQLite Storage | ✅ Active |
    | CSV Export | ✅ Active |
    | Excel Export | ✅ Active |
    | Attendance Dashboard | ✅ This Page |
    | Streamlit Web App | ✅ Running |

    ### Technologies
    - Python 3.8+, OpenCV 4.x, MediaPipe, Matplotlib
    - SQLite, Pandas, Streamlit, Tkinter

    ### How to Launch Systems
    ```bash
    # CLI Menu
    python main.py

    # Streamlit Web App
    streamlit run app_streamlit.py
    ```

    ### Confidence Threshold
    LBPH distance < **80** → recognised (lower = stricter)

    ### Anti-Spoofing
    Requires **2 blinks** within ~5 seconds to declare a face **LIVE**.
    Press **`s`** in the recognition window to toggle.
    """)
