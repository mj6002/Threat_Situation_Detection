"""Parametrised tests for SQLiteAlertStore and CSVAlertStore backends."""
from __future__ import annotations

import csv
import sqlite3
from pathlib import Path

import pytest
from app.alert_store import (
    ALERT_COLUMNS,
    CSVAlertStore,
    SQLiteAlertStore,
    detector_display_label,
)


def _make_store(backend: str, tmp_path: Path):
    if backend == "sqlite":
        return SQLiteAlertStore(tmp_path / "alerts.db")
    return CSVAlertStore(tmp_path / "alerts.csv")


@pytest.mark.parametrize("backend", ["sqlite", "csv"])
def test_add_list_filter_update_and_export(backend: str, tmp_path: Path) -> None:
    """Verify CRUD, filtering, reviewer updates, and CSV export on both backends."""
    store = _make_store(backend, tmp_path)

    id1 = store.add_alert(
        source="umn_s1_q01.avi",
        segment_start=15.0,
        segment_end=17.5,
        detector="crowd",
        score=0.72,
        confidence=0.88,
        fused_score=0.72,
        created_at="2026-12-10T10:00:00Z",
    )
    id2 = store.add_alert(
        source="clip_staged_01.mp4",
        segment_start=4.0,
        segment_end=6.5,
        detector="harassment_risk",
        score=0.85,
        confidence=0.92,
        fused_score=0.85,
        created_at="2026-12-11T12:30:00Z",
    )
    assert id2 > id1

    all_rows = store.list_alerts()
    assert [r["id"] for r in all_rows] == [id2, id1]
    assert all_rows[0]["status"] == "new"

    assert len(store.list_alerts({"detector": "harassment_risk"})) == 1
    assert len(store.list_alerts({"source": "umn_s1_q01.avi"})) == 1
    assert len(store.list_alerts({"date_from": "2026-12-11", "date_to": "2026-12-11"})) == 1

    ok = store.update_status(id2, "confirmed", "Clear ring formation")
    assert ok is True
    assert store.update_status(99999, "dismissed", "missing") is False

    confirmed = store.list_alerts({"status": "confirmed"})
    assert len(confirmed) == 1
    assert confirmed[0]["id"] == id2
    assert confirmed[0]["reviewer_note"] == "Clear ring formation"

    with pytest.raises(ValueError, match="Invalid alert status"):
        store.add_alert(
            source="x.avi",
            segment_start=0.0,
            segment_end=2.5,
            detector="crowd",
            score=0.7,
            confidence=0.8,
            fused_score=0.7,
            status="bogus",
        )

    export_path = tmp_path / "exported.csv"
    store.export_csv(export_path, {"status": "confirmed"})
    with export_path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        assert tuple(reader.fieldnames or ()) == ALERT_COLUMNS
        exported = list(reader)
    assert len(exported) == 1
    assert exported[0]["detector"] == "harassment_risk"


def test_sqlite_wal_mode_enabled(tmp_path: Path) -> None:
    """Confirm SQLiteAlertStore configures WAL journal mode."""
    db_path = tmp_path / "wal_check.db"
    SQLiteAlertStore(db_path)
    conn = sqlite3.connect(str(db_path))
    try:
        mode = conn.execute("PRAGMA journal_mode;").fetchone()[0]
    finally:
        conn.close()
    assert str(mode).lower() == "wal"


def test_detector_display_label_maps_risk_pattern() -> None:
    """Internal harassment_risk key must render as 'Risk-pattern' in UI."""
    assert detector_display_label("harassment_risk") == "Risk-pattern"
    assert detector_display_label("crowd") == "Crowd"
    assert detector_display_label("violence") == "Violence"

