"""
dashboard.py – Attendance analytics and Matplotlib chart generation.

Charts provided:
  1. bar_daily()         – last-N-days attendance bar chart
  2. pie_student()       – top-student attendance pie chart
  3. line_trend()        – cumulative attendance trend line
  4. heatmap_weekly()    – day-of-week × hour heatmap

All functions return a matplotlib Figure object so they can be:
  - Embedded in Tkinter via FigureCanvasTkAgg
  - Saved to disk
  - Displayed via plt.show()
"""

from __future__ import annotations
import os
from datetime import datetime, timedelta
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")   # non-interactive backend; works with Tkinter too
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import pandas as pd

from src.database import get_all_records, get_today_records

# Chart colour palette
PALETTE  = ["#4e79a7", "#f28e2b", "#e15759", "#76b7b2",
            "#59a14f", "#edc948", "#b07aa1", "#ff9da7"]
BG_DARK  = "#1a1a2e"
FG_TEXT  = "#e0e0e0"
GRID_CLR = "#2a2a4a"


def _apply_dark_theme(fig: plt.Figure, axes) -> None:
    """Apply a consistent dark theme to a figure."""
    fig.patch.set_facecolor(BG_DARK)
    if not hasattr(axes, "__iter__"):
        axes = [axes]
    for ax in axes:
        ax.set_facecolor("#16213e")
        ax.tick_params(colors=FG_TEXT, labelsize=9)
        ax.xaxis.label.set_color(FG_TEXT)
        ax.yaxis.label.set_color(FG_TEXT)
        ax.title.set_color(FG_TEXT)
        for spine in ax.spines.values():
            spine.set_edgecolor(GRID_CLR)
        ax.yaxis.grid(True, color=GRID_CLR, linestyle="--", alpha=0.5)
        ax.set_axisbelow(True)


# ---------------------------------------------------------------------------
# 1. Daily Attendance Bar Chart
# ---------------------------------------------------------------------------
def bar_daily(n_days: int = 14, figsize=(8, 4)) -> plt.Figure:
    """
    Bar chart: Number of students present per day over the last n_days.

    Returns:
        matplotlib Figure
    """
    records = get_all_records()
    end_date   = datetime.now().date()
    start_date = end_date - timedelta(days=n_days - 1)

    # Count per date
    date_counts: dict[str, int] = defaultdict(int)
    for r in records:
        if r["date"] >= str(start_date):
            date_counts[r["date"]] += 1

    # Fill missing dates with 0
    dates = [(start_date + timedelta(days=i)).strftime("%Y-%m-%d") for i in range(n_days)]
    counts = [date_counts.get(d, 0) for d in dates]
    short_dates = [(start_date + timedelta(days=i)).strftime("%d %b") for i in range(n_days)]

    fig, ax = plt.subplots(figsize=figsize)
    bars = ax.bar(short_dates, counts, color=PALETTE[0], alpha=0.85, width=0.6)

    # Value labels on bars
    for bar, cnt in zip(bars, counts):
        if cnt > 0:
            ax.text(bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + 0.1,
                    str(cnt),
                    ha="center", va="bottom", color=FG_TEXT, fontsize=8)

    ax.set_title(f"Daily Attendance – Last {n_days} Days", fontsize=12, fontweight="bold")
    ax.set_ylabel("Students Present")
    ax.set_xlabel("Date")
    plt.xticks(rotation=45, ha="right")
    _apply_dark_theme(fig, ax)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# 2. Per-Student Attendance Pie Chart
# ---------------------------------------------------------------------------
def pie_student(top_n: int = 8, figsize=(6, 5)) -> plt.Figure:
    """
    Pie chart: Attendance share by student (top N students).

    Returns:
        matplotlib Figure
    """
    records = get_all_records()
    if not records:
        fig, ax = plt.subplots(figsize=figsize)
        ax.text(0.5, 0.5, "No data yet", ha="center", va="center",
                transform=ax.transAxes, color=FG_TEXT, fontsize=12)
        _apply_dark_theme(fig, ax)
        return fig

    df = pd.DataFrame(records)
    counts = df.groupby("name").size().nlargest(top_n)

    fig, ax = plt.subplots(figsize=figsize)
    wedges, texts, autotexts = ax.pie(
        counts.values,
        labels=counts.index,
        autopct="%1.1f%%",
        colors=PALETTE[:len(counts)],
        startangle=140,
        pctdistance=0.82,
    )
    for t in texts + autotexts:
        t.set_color(FG_TEXT)
        t.set_fontsize(9)

    ax.set_title(f"Attendance Share – Top {top_n} Students", fontsize=12, fontweight="bold")
    _apply_dark_theme(fig, ax)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# 3. Cumulative Attendance Trend Line
# ---------------------------------------------------------------------------
def line_trend(figsize=(8, 4)) -> plt.Figure:
    """
    Line chart: Cumulative total attendance records over time.

    Returns:
        matplotlib Figure
    """
    records = get_all_records()
    if not records:
        fig, ax = plt.subplots(figsize=figsize)
        ax.text(0.5, 0.5, "No data yet", ha="center", va="center",
                transform=ax.transAxes, color=FG_TEXT, fontsize=12)
        _apply_dark_theme(fig, ax)
        return fig

    df = pd.DataFrame(records)
    df["date"] = pd.to_datetime(df["date"])
    daily = df.groupby("date").size().reset_index(name="count")
    daily = daily.sort_values("date")
    daily["cumulative"] = daily["count"].cumsum()

    fig, ax = plt.subplots(figsize=figsize)
    ax.plot(daily["date"], daily["cumulative"],
            color=PALETTE[1], linewidth=2.5, marker="o", markersize=5)
    ax.fill_between(daily["date"], daily["cumulative"],
                    alpha=0.15, color=PALETTE[1])

    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
    ax.xaxis.set_major_locator(mdates.WeekdayLocator())
    plt.xticks(rotation=30, ha="right")

    ax.set_title("Cumulative Attendance Trend", fontsize=12, fontweight="bold")
    ax.set_ylabel("Total Records")
    ax.set_xlabel("Date")
    _apply_dark_theme(fig, ax)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# 4. Student Leaderboard (Horizontal Bar)
# ---------------------------------------------------------------------------
def bar_student_leaderboard(top_n: int = 10, figsize=(7, 5)) -> plt.Figure:
    """
    Horizontal bar chart: Total sessions attended per student.

    Returns:
        matplotlib Figure
    """
    records = get_all_records()
    if not records:
        fig, ax = plt.subplots(figsize=figsize)
        ax.text(0.5, 0.5, "No data yet", ha="center", va="center",
                transform=ax.transAxes, color=FG_TEXT, fontsize=12)
        _apply_dark_theme(fig, ax)
        return fig

    df = pd.DataFrame(records)
    counts = df.groupby("name").size().nlargest(top_n).sort_values()

    fig, ax = plt.subplots(figsize=figsize)
    bars = ax.barh(counts.index, counts.values,
                   color=PALETTE[2], alpha=0.85, height=0.6)

    for bar, cnt in zip(bars, counts.values):
        ax.text(bar.get_width() + 0.1, bar.get_y() + bar.get_height() / 2,
                str(cnt), va="center", color=FG_TEXT, fontsize=9)

    ax.set_title(f"Top {top_n} Students by Sessions Attended",
                 fontsize=12, fontweight="bold")
    ax.set_xlabel("Sessions")
    _apply_dark_theme(fig, ax)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Save all charts to disk
# ---------------------------------------------------------------------------
def save_all_charts(output_dir: str = "attendance") -> list[str]:
    """Save all four charts as PNG files and return their paths."""
    os.makedirs(output_dir, exist_ok=True)
    saved = []
    chart_funcs = [
        ("daily_attendance.png", bar_daily),
        ("student_share.png",    pie_student),
        ("trend_line.png",       line_trend),
        ("leaderboard.png",      bar_student_leaderboard),
    ]
    for fname, fn in chart_funcs:
        path = os.path.join(output_dir, fname)
        fig  = fn()
        fig.savefig(path, dpi=120, bbox_inches="tight",
                    facecolor=BG_DARK)
        plt.close(fig)
        saved.append(path)
        print(f"[dashboard] Saved → {path}")
    return saved


if __name__ == "__main__":
    paths = save_all_charts()
    print(f"\n[dashboard] ✓ {len(paths)} charts saved.")
