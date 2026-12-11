"""Alert persistence backends (SQLite WAL + CSV fallback) for human review."""
from __future__ import annotations

import csv
import sqlite3
from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

VALID_STATUSES: tuple[str, ...] = ("new", "confirmed", "false_alarm", "dismissed")

ALERT_COLUMNS: tuple[str, ...] = (
    "id",
    "created_at",
    "source",
    "segment_start",
    "segment_end",
    "detector",
    "score",
    "confidence",
    "fused_score",
    "status",
    "reviewer_note",
)

DETECTOR_UI_LABELS: dict[str, str] = {
    "harassment_risk": "Risk-pattern",
    "crowd": "Crowd",
    "violence": "Violence",
}


def detector_display_label(detector_name: str) -> str:
    """Map an internal detector contract key to its UI display label."""
    key = str(detector_name).strip()
    if key in DETECTOR_UI_LABELS:
        return DETECTOR_UI_LABELS[key]
    return key.replace("_", " ").title() if key else "Unknown"


def _utc_now_iso() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _validate_status(status: str) -> str:
    cleaned = str(status).strip()
    if cleaned not in VALID_STATUSES:
        raise ValueError(f"Invalid alert status '{status}'. Must be one of {VALID_STATUSES}")
    return cleaned


def _normalize_row(raw: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "id": int(raw["id"]),
        "created_at": str(raw["created_at"]),
        "source": str(raw["source"]),
        "segment_start": float(raw["segment_start"]),
        "segment_end": float(raw["segment_end"]),
        "detector": str(raw["detector"]),
        "score": float(raw["score"]),
        "confidence": float(raw["confidence"]),
        "fused_score": float(raw["fused_score"]),
        "status": str(raw["status"]),
        "reviewer_note": str(raw.get("reviewer_note") or ""),
    }


def _matches_filters(row: Mapping[str, Any], filters: Mapping[str, Any] | None) -> bool:
    if not filters:
        return True

    for col in ("source", "detector", "status"):
        val = filters.get(col)
        if val is None or val == "" or val == "All":
            continue
        if isinstance(val, Sequence) and not isinstance(val, (str, bytes)):
            allowed = {str(x) for x in val if x not in (None, "", "All")}
            if allowed and str(row[col]) not in allowed:
                return False
        elif str(row[col]) != str(val):
            return False

    date_part = str(row["created_at"])[:10]
    date_from = filters.get("date_from")
    if date_from and date_part < str(date_from)[:10]:
        return False
    date_to = filters.get("date_to")
    return not (date_to and date_part > str(date_to)[:10])


class AlertStore(ABC):
    """Abstract interface for logging and reviewing detected threat alerts."""

    @abstractmethod
    def add_alert(
        self,
        *,
        source: str,
        segment_start: float,
        segment_end: float,
        detector: str,
        score: float,
        confidence: float,
        fused_score: float,
        status: str = "new",
        reviewer_note: str = "",
        created_at: str | None = None,
    ) -> int:
        """Persist a new alert row and return its integer ``id``."""

    @abstractmethod
    def list_alerts(self, filters: Mapping[str, Any] | None = None) -> list[dict[str, Any]]:
        """Return matching alerts ordered newest-first."""

    @abstractmethod
    def update_status(
        self,
        alert_id: int,
        status: str,
        reviewer_note: str | None = None,
    ) -> bool:
        """Update an alert's review status and optional reviewer note."""

    def export_csv(
        self,
        out_path: str | Path,
        filters: Mapping[str, Any] | None = None,
    ) -> Path:
        """Export filtered alerts to ``out_path`` and return the written path."""
        rows = self.list_alerts(filters)
        target = Path(out_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("w", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(ALERT_COLUMNS))
            writer.writeheader()
            writer.writerows(rows)
        return target


class SQLiteAlertStore(AlertStore):
    """SQLite alert store using WAL mode and parameterised queries."""

    def __init__(self, db_path: str | Path = Path("outputs/alerts.db")) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=5.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA busy_timeout=5000;")
        return conn

    def _init_schema(self) -> None:
        conn = self._connect()
        try:
            with conn:
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS alerts (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        created_at TEXT NOT NULL,
                        source TEXT NOT NULL,
                        segment_start REAL NOT NULL,
                        segment_end REAL NOT NULL,
                        detector TEXT NOT NULL,
                        score REAL NOT NULL,
                        confidence REAL NOT NULL,
                        fused_score REAL NOT NULL,
                        status TEXT NOT NULL,
                        reviewer_note TEXT NOT NULL DEFAULT ''
                    )
                    """
                )
        finally:
            conn.close()

    def add_alert(
        self,
        *,
        source: str,
        segment_start: float,
        segment_end: float,
        detector: str,
        score: float,
        confidence: float,
        fused_score: float,
        status: str = "new",
        reviewer_note: str = "",
        created_at: str | None = None,
    ) -> int:
        valid_status = _validate_status(status)
        ts = str(created_at) if created_at is not None else _utc_now_iso()
        conn = self._connect()
        try:
            with conn:
                cur = conn.execute(
                    """
                    INSERT INTO alerts (
                        created_at, source, segment_start, segment_end,
                        detector, score, confidence, fused_score, status, reviewer_note
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        ts,
                        str(source),
                        float(segment_start),
                        float(segment_end),
                        str(detector),
                        float(score),
                        float(confidence),
                        float(fused_score),
                        valid_status,
                        str(reviewer_note or ""),
                    ),
                )
                return int(cur.lastrowid)
        finally:
            conn.close()

    def list_alerts(self, filters: Mapping[str, Any] | None = None) -> list[dict[str, Any]]:
        clauses: list[str] = []
        params: list[Any] = []
        if filters:
            for col in ("source", "detector", "status"):
                val = filters.get(col)
                if val is None or val == "" or val == "All":
                    continue
                if isinstance(val, Sequence) and not isinstance(val, (str, bytes)):
                    allowed = [str(x) for x in val if x not in (None, "", "All")]
                    if allowed:
                        placeholders = ",".join("?" for _ in allowed)
                        clauses.append(f"{col} IN ({placeholders})")
                        params.extend(allowed)
                else:
                    clauses.append(f"{col} = ?")
                    params.append(str(val))
            date_from = filters.get("date_from")
            if date_from:
                clauses.append("substr(created_at, 1, 10) >= ?")
                params.append(str(date_from)[:10])
            date_to = filters.get("date_to")
            if date_to:
                clauses.append("substr(created_at, 1, 10) <= ?")
                params.append(str(date_to)[:10])

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = f"SELECT {', '.join(ALERT_COLUMNS)} FROM alerts {where_sql} ORDER BY id DESC"

        conn = self._connect()
        try:
            rows = conn.execute(sql, params).fetchall()
            return [_normalize_row(dict(r)) for r in rows]
        finally:
            conn.close()

    def update_status(
        self,
        alert_id: int,
        status: str,
        reviewer_note: str | None = None,
    ) -> bool:
        valid_status = _validate_status(status)
        conn = self._connect()
        try:
            with conn:
                if reviewer_note is None:
                    cur = conn.execute(
                        "UPDATE alerts SET status = ? WHERE id = ?",
                        (valid_status, int(alert_id)),
                    )
                else:
                    cur = conn.execute(
                        "UPDATE alerts SET status = ?, reviewer_note = ? WHERE id = ?",
                        (valid_status, str(reviewer_note), int(alert_id)),
                    )
                return cur.rowcount > 0
        finally:
            conn.close()


class CSVAlertStore(AlertStore):
    """CSV fallback alert store matching ``SQLiteAlertStore`` semantics."""

    def __init__(self, csv_path: str | Path = Path("outputs/alerts.csv")) -> None:
        self.csv_path = Path(csv_path)
        self.csv_path.parent.mkdir(parents=True, exist_ok=True)
        if not self.csv_path.exists():
            self._write_all([])

    def _read_all(self) -> list[dict[str, Any]]:
        if not self.csv_path.exists():
            return []
        with self.csv_path.open("r", encoding="utf-8", newline="") as fh:
            reader = csv.DictReader(fh)
            return [_normalize_row(row) for row in reader if row.get("id")]

    def _write_all(self, rows: Sequence[Mapping[str, Any]]) -> None:
        self.csv_path.parent.mkdir(parents=True, exist_ok=True)
        with self.csv_path.open("w", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(ALERT_COLUMNS))
            writer.writeheader()
            writer.writerows(rows)

    def add_alert(
        self,
        *,
        source: str,
        segment_start: float,
        segment_end: float,
        detector: str,
        score: float,
        confidence: float,
        fused_score: float,
        status: str = "new",
        reviewer_note: str = "",
        created_at: str | None = None,
    ) -> int:
        valid_status = _validate_status(status)
        ts = str(created_at) if created_at is not None else _utc_now_iso()
        rows = self._read_all()
        next_id = (max((int(r["id"]) for r in rows), default=0)) + 1
        rows.append(
            _normalize_row(
                {
                    "id": next_id,
                    "created_at": ts,
                    "source": source,
                    "segment_start": segment_start,
                    "segment_end": segment_end,
                    "detector": detector,
                    "score": score,
                    "confidence": confidence,
                    "fused_score": fused_score,
                    "status": valid_status,
                    "reviewer_note": reviewer_note or "",
                }
            )
        )
        self._write_all(rows)
        return next_id

    def list_alerts(self, filters: Mapping[str, Any] | None = None) -> list[dict[str, Any]]:
        rows = self._read_all()
        matched = [r for r in rows if _matches_filters(r, filters)]
        matched.sort(key=lambda r: int(r["id"]), reverse=True)
        return matched

    def update_status(
        self,
        alert_id: int,
        status: str,
        reviewer_note: str | None = None,
    ) -> bool:
        valid_status = _validate_status(status)
        rows = self._read_all()
        updated = False
        for row in rows:
            if int(row["id"]) == int(alert_id):
                row["status"] = valid_status
                if reviewer_note is not None:
                    row["reviewer_note"] = str(reviewer_note)
                updated = True
                break
        if updated:
            self._write_all(rows)
        return updated


def open_alert_store(
    backend: str = "sqlite",
    db_path: str | Path = Path("outputs/alerts.db"),
    csv_path: str | Path = Path("outputs/alerts.csv"),
) -> AlertStore:
    """Create a configured ``SQLiteAlertStore`` or ``CSVAlertStore`` instance."""
    kind = backend.strip().lower()
    if kind == "sqlite":
        return SQLiteAlertStore(db_path)
    if kind == "csv":
        return CSVAlertStore(csv_path)
    raise ValueError(f"Unknown alert store backend '{backend}'. Expected 'sqlite' or 'csv'.")

