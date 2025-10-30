"""In-memory report store for diagnostics.

This stores the most recent reports in-memory (useful for development/tests).
"""
from collections import deque
from threading import Lock

# keep last 200 reports
_store = deque(maxlen=200)
_lock = Lock()


def add_report(report: dict):
    with _lock:
        _store.appendleft(report)


def get_reports(limit: int = 50):
    with _lock:
        return list(_store)[:limit]


def clear_reports():
    with _lock:
        _store.clear()
