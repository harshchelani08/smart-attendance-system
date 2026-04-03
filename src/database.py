"""
database.py – SQLite integration for the Smart Attendance System.

Table schema (v2):
    attendance(
        id         INTEGER PRIMARY KEY AUTOINCREMENT,
        name       TEXT    NOT NULL,
        student_id TEXT    NOT NULL,
        date       TEXT    NOT NULL,   -- YYYY-MM-DD
        time       TEXT    NOT NULL,   -- HH:MM:SS
        subject    TEXT    DEFAULT 'General'
    )
"""

import os
import sqlite3
from src.utils import ATTENDANCE_DB, get_date, get_time, ensure_dirs


# ---------------------------------------------------------------------------
# Database Initialisation  (migration-safe)
# ---------------------------------------------------------------------------
def init_db() -> None:
    """
    Create the attendance table if it does not already exist.
    Safely adds `subject` column if upgrading from v1 schema.
    """
    ensure_dirs()
    conn   = sqlite3.connect(ATTENDANCE_DB)
    cursor = conn.cursor()

    # Create table if not present
    cursor.execute(
        """
        CREATE TABLE IF NOT EXISTS attendance (
            id         INTEGER PRIMARY KEY AUTOINCREMENT,
            name       TEXT    NOT NULL,
            student_id TEXT    NOT NULL,
            date       TEXT    NOT NULL,
            time       TEXT    NOT NULL,
            subject    TEXT    DEFAULT 'General'
        )
        """
    )

    # Migration: add `subject` column to existing databases
    try:
        cursor.execute("ALTER TABLE attendance ADD COLUMN subject TEXT DEFAULT 'General'")
    except sqlite3.OperationalError:
        pass  # Column already exists → skip

    conn.commit()
    conn.close()


# ---------------------------------------------------------------------------
# Write Operations
# ---------------------------------------------------------------------------
def mark_attendance(name: str, student_id: str,
                    subject: str = "General") -> bool:
    """
    Insert an attendance record for today if not already marked for this
    student + subject combination today.

    Returns:
        True  – newly marked.
        False – already marked today for this subject.
    """
    today = get_date()
    now   = get_time()
    conn  = sqlite3.connect(ATTENDANCE_DB)
    cursor = conn.cursor()

    cursor.execute(
        "SELECT id FROM attendance WHERE student_id=? AND date=? AND subject=?",
        (student_id, today, subject),
    )
    if cursor.fetchone():
        conn.close()
        return False

    cursor.execute(
        "INSERT INTO attendance (name, student_id, date, time, subject)"
        " VALUES (?, ?, ?, ?, ?)",
        (name, student_id, today, now, subject),
    )
    conn.commit()
    conn.close()
    return True


# ---------------------------------------------------------------------------
# Read Operations
# ---------------------------------------------------------------------------
def get_today_records(subject: str | None = None) -> list[dict]:
    """
    Retrieve today's attendance records, optionally filtered by subject.
    """
    today  = get_date()
    conn   = sqlite3.connect(ATTENDANCE_DB)
    conn.row_factory = sqlite3.Row
    cursor = conn.cursor()

    if subject:
        cursor.execute(
            "SELECT * FROM attendance WHERE date=? AND subject=? ORDER BY time ASC",
            (today, subject),
        )
    else:
        cursor.execute(
            "SELECT * FROM attendance WHERE date=? ORDER BY time ASC",
            (today,),
        )
    rows = [dict(r) for r in cursor.fetchall()]
    conn.close()
    return rows


def get_all_records() -> list[dict]:
    """Retrieve every attendance record ordered by date desc, time asc."""
    conn = sqlite3.connect(ATTENDANCE_DB)
    conn.row_factory = sqlite3.Row
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM attendance ORDER BY date DESC, time ASC")
    rows = [dict(r) for r in cursor.fetchall()]
    conn.close()
    return rows


def get_records_by_date(date_str: str, subject: str | None = None) -> list[dict]:
    """Retrieve records for a specific date, optionally filtered by subject."""
    conn = sqlite3.connect(ATTENDANCE_DB)
    conn.row_factory = sqlite3.Row
    cursor = conn.cursor()
    if subject:
        cursor.execute(
            "SELECT * FROM attendance WHERE date=? AND subject=? ORDER BY time ASC",
            (date_str, subject),
        )
    else:
        cursor.execute(
            "SELECT * FROM attendance WHERE date=? ORDER BY time ASC",
            (date_str,),
        )
    rows = [dict(r) for r in cursor.fetchall()]
    conn.close()
    return rows


def get_all_dates() -> list[str]:
    """Return a sorted list of unique dates that have attendance records."""
    conn   = sqlite3.connect(ATTENDANCE_DB)
    cursor = conn.cursor()
    cursor.execute("SELECT DISTINCT date FROM attendance ORDER BY date DESC")
    dates  = [row[0] for row in cursor.fetchall()]
    conn.close()
    return dates


def get_all_subjects() -> list[str]:
    """Return all unique subject names recorded in the DB."""
    conn   = sqlite3.connect(ATTENDANCE_DB)
    cursor = conn.cursor()
    cursor.execute("SELECT DISTINCT subject FROM attendance ORDER BY subject ASC")
    subjects = [row[0] for row in cursor.fetchall()]
    conn.close()
    return subjects if subjects else ["General"]
