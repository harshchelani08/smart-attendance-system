"""
analytics.py – Attendance analytics and Excel export.

Functions:
  - daily_summary()       : Print a table of attendance per date.
  - export_to_excel()     : Write all records to attendance/attendance.xlsx.
  - today_summary()       : Print today's attendance list.
"""

import os
from collections import defaultdict
import pandas as pd

from src.database import get_all_records, get_today_records, get_all_dates, get_records_by_date
from src.utils    import ATTENDANCE_EXCEL, get_date


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _records_to_dataframe(records: list[dict]) -> pd.DataFrame:
    """Convert a list of DB-row dicts to a formatted DataFrame."""
    if not records:
        return pd.DataFrame(columns=["Name", "Student ID", "Date", "Time"])
    df = pd.DataFrame(records)
    df = df.rename(columns={"student_id": "Student ID", "name": "Name",
                             "date": "Date", "time": "Time"})
    return df[["Name", "Student ID", "Date", "Time"]]


# ---------------------------------------------------------------------------
# Daily Summary
# ---------------------------------------------------------------------------
def daily_summary() -> None:
    """
    Print a formatted table showing the number of students present on each
    date that has attendance records.
    """
    records = get_all_records()

    if not records:
        print("[analytics] No attendance records found.")
        return

    date_counts: dict[str, int] = defaultdict(int)
    for row in records:
        date_counts[row["date"]] += 1

    print("\n" + "=" * 40)
    print("   ATTENDANCE DAILY SUMMARY")
    print("=" * 40)
    print(f"{'Date':<14}{'Students Present':>16}")
    print("-" * 40)
    for date in sorted(date_counts.keys(), reverse=True):
        print(f"{date:<14}{date_counts[date]:>16}")
    print("=" * 40)
    print(f"Total records: {len(records)}\n")


def today_summary() -> None:
    """Print today's attendance list to the console."""
    records = get_today_records()
    today   = get_date()

    print(f"\n{'=' * 50}")
    print(f"  TODAY'S ATTENDANCE  ({today})")
    print("=" * 50)

    if not records:
        print("  No attendance marked yet today.")
    else:
        print(f"  {'#':<4} {'Name':<22} {'ID':<10} {'Time'}")
        print("  " + "-" * 46)
        for i, row in enumerate(records, 1):
            print(f"  {i:<4} {row['name']:<22} {row['student_id']:<10} {row['time']}")
    print(f"{'=' * 50}\n")
    print(f"  Total present today: {len(records)}")


# ---------------------------------------------------------------------------
# Export to Excel
# ---------------------------------------------------------------------------
def export_to_excel() -> str:
    """
    Export all attendance records to an Excel file.

    Returns:
        Path to the generated .xlsx file.
    """
    records = get_all_records()
    df      = _records_to_dataframe(records)

    os.makedirs(os.path.dirname(ATTENDANCE_EXCEL), exist_ok=True)

    with pd.ExcelWriter(ATTENDANCE_EXCEL, engine="openpyxl") as writer:
        # Full attendance sheet
        df.to_excel(writer, sheet_name="All Attendance", index=False)

        # Per-date sheets
        for date in sorted(df["Date"].unique(), reverse=True):
            day_df = df[df["Date"] == date].drop(columns=["Date"])
            sheet  = date.replace("-", "_")     # e.g. 2026_04_03
            day_df.to_excel(writer, sheet_name=sheet[:31], index=False)  # sheet name ≤ 31 chars

        # Summary sheet
        if not df.empty:
            summary = (
                df.groupby("Date")
                  .size()
                  .reset_index(name="Students Present")
                  .sort_values("Date", ascending=False)
            )
            summary.to_excel(writer, sheet_name="Daily Summary", index=False)

    print(f"[analytics] ✓ Excel report saved → {ATTENDANCE_EXCEL}")
    return ATTENDANCE_EXCEL


# ---------------------------------------------------------------------------
# Entry point for standalone use
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    today_summary()
    daily_summary()
    export_to_excel()
