"""SQLite persistence service for Sentinel Vision alerts, review notes, run logs, and eval artefacts."""
from __future__ import annotations

import json
import sqlite3
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import yaml
from app.alert_store import SQLiteAlertStore, detector_display_label


def classify_risk_level(
    fused_score: float,
    critical_threshold: float = 0.6,
    elevated_threshold: float = 0.35,
) -> str:
    """Categorise risk score into Critical, Elevated, or Normal using configured thresholds."""
    if fused_score >= critical_threshold:
        return "Critical"
    if fused_score >= elevated_threshold:
        return "Elevated"
    return "Normal"


def review_status_display(status: str) -> str:
    """Human-readable label for stored alert review status."""
    mapping = {
        "new": "Pending Review",
        "confirmed": "Reviewed (Confirmed)",
        "false_alarm": "Reviewed (False Alarm)",
        "dismissed": "Dismissed",
    }
    return mapping.get(status, status)


class AlertService:
    """Unified SQLite-backed incident store and analysis history tracker."""

    def __init__(
        self,
        db_path: str | Path = Path("outputs/alerts.db"),
        evidence_dir: str | Path = Path("outputs/alert_frames"),
        critical_threshold: float = 0.6,
        elevated_threshold: float = 0.35,
    ) -> None:
        self.db_path = Path(db_path)
        self.evidence_dir = Path(evidence_dir)
        self.critical_threshold = float(critical_threshold)
        self.elevated_threshold = float(elevated_threshold)
        self.store = SQLiteAlertStore(self.db_path)
        self._init_extra_tables()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=5.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA busy_timeout=5000;")
        return conn

    def _init_extra_tables(self) -> None:
        conn = self._connect()
        try:
            with conn:
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS alert_metadata (
                        alert_id INTEGER PRIMARY KEY,
                        risk_level TEXT NOT NULL,
                        explanation TEXT NOT NULL DEFAULT '',
                        evidence_path TEXT NOT NULL DEFAULT '',
                        detector_scores_json TEXT NOT NULL DEFAULT '{}'
                    )
                    """
                )
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS analysis_runs (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        created_at TEXT NOT NULL,
                        source TEXT NOT NULL,
                        total_segments INTEGER NOT NULL,
                        duration_s REAL NOT NULL,
                        processing_s REAL NOT NULL,
                        alerts_raised INTEGER NOT NULL,
                        max_fused_score REAL NOT NULL,
                        detectors_active TEXT NOT NULL,
                        calibrated_v2 INTEGER NOT NULL DEFAULT 0
                    )
                    """
                )
        finally:
            conn.close()

    def save_evidence_frame(self, alert_id: int, frame_bgr: np.ndarray | None) -> str:
        """Persist a single evidence frame PNG under ``outputs/alert_frames/`` if available."""
        if frame_bgr is None or not isinstance(frame_bgr, np.ndarray) or frame_bgr.size == 0:
            return ""
        self.evidence_dir.mkdir(parents=True, exist_ok=True)
        out = self.evidence_dir / f"alert_{alert_id}.png"
        cv2.imwrite(str(out), frame_bgr)
        return out.as_posix()

    def record_alert(
        self,
        *,
        source: str,
        segment_start: float,
        segment_end: float,
        detector: str,
        score: float,
        confidence: float,
        fused_score: float,
        explanation: str = "",
        detector_scores: Mapping[str, float] | None = None,
        evidence_frame_bgr: np.ndarray | None = None,
    ) -> int:
        """Insert an alert into SQLite plus companion explanation/evidence metadata."""
        alert_id = self.store.add_alert(
            source=source,
            segment_start=segment_start,
            segment_end=segment_end,
            detector=detector,
            score=score,
            confidence=confidence,
            fused_score=fused_score,
            status="new",
            reviewer_note="",
        )
        evidence_path = self.save_evidence_frame(alert_id, evidence_frame_bgr)
        risk_level = classify_risk_level(fused_score, self.critical_threshold, self.elevated_threshold)
        scores_json = json.dumps({k: round(float(v), 4) for k, v in (detector_scores or {}).items()})

        conn = self._connect()
        try:
            with conn:
                conn.execute(
                    """
                    INSERT OR REPLACE INTO alert_metadata (
                        alert_id, risk_level, explanation, evidence_path, detector_scores_json
                    ) VALUES (?, ?, ?, ?, ?)
                    """,
                    (alert_id, risk_level, explanation, evidence_path, scores_json),
                )
        finally:
            conn.close()
        return alert_id

    def list_enriched_alerts(self, filters: Mapping[str, Any] | None = None) -> list[dict[str, Any]]:
        """List alerts merged with risk levels, explanations, and evidence frame paths."""
        base_filters = dict(filters or {})
        risk_filter = base_filters.pop("risk_level", None)
        base_rows = self.store.list_alerts(base_filters)
        if not base_rows:
            return []

        conn = self._connect()
        try:
            meta_rows = conn.execute(
                "SELECT alert_id, risk_level, explanation, evidence_path, detector_scores_json FROM alert_metadata"
            ).fetchall()
        finally:
            conn.close()

        meta_map = {int(r["alert_id"]): dict(r) for r in meta_rows}
        enriched: list[dict[str, Any]] = []
        for row in base_rows:
            aid = int(row["id"])
            meta = meta_map.get(aid, {})
            level = str(
                meta.get("risk_level")
                or classify_risk_level(
                    float(row["fused_score"]),
                    self.critical_threshold,
                    self.elevated_threshold,
                )
            )
            if risk_filter and risk_filter != "All" and level != risk_filter:
                continue

            item = dict(row)
            item["detector_label"] = detector_display_label(row["detector"])
            item["risk_level"] = level
            item["review_label"] = review_status_display(row["status"])
            item["explanation"] = str(meta.get("explanation") or "")
            item["evidence_path"] = str(meta.get("evidence_path") or "")
            try:
                item["detector_scores"] = json.loads(str(meta.get("detector_scores_json") or "{}"))
            except ValueError:
                item["detector_scores"] = {}
            enriched.append(item)
        return enriched

    def update_review(
        self,
        alert_id: int,
        status: str,
        reviewer_note: str | None = None,
    ) -> bool:
        """Persist human review decision and note via ``SQLiteAlertStore``."""
        return self.store.update_status(alert_id, status, reviewer_note)

    def export_csv(self, out_path: str | Path, filters: Mapping[str, Any] | None = None) -> Path:
        """Export matching alerts via ``SQLiteAlertStore.export_csv``."""
        return self.store.export_csv(out_path, filters)

    def record_analysis_run(
        self,
        *,
        source: str,
        total_segments: int,
        duration_s: float,
        processing_s: float,
        alerts_raised: int,
        max_fused_score: float,
        detectors_active: list[str],
        calibrated_v2: bool = False,
    ) -> int:
        """Persist one completed video analysis run summary."""
        created_at = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
        conn = self._connect()
        try:
            with conn:
                cur = conn.execute(
                    """
                    INSERT INTO analysis_runs (
                        created_at, source, total_segments, duration_s,
                        processing_s, alerts_raised, max_fused_score,
                        detectors_active, calibrated_v2
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        created_at,
                        str(source),
                        int(total_segments),
                        float(duration_s),
                        float(processing_s),
                        int(alerts_raised),
                        float(max_fused_score),
                        ", ".join(detectors_active),
                        1 if calibrated_v2 else 0,
                    ),
                )
                return int(cur.lastrowid)
        finally:
            conn.close()

    def list_analysis_runs(self, limit: int = 50) -> list[dict[str, Any]]:
        """Return recent recorded analysis runs newest-first."""
        conn = self._connect()
        try:
            rows = conn.execute(
                """
                SELECT id, created_at, source, total_segments, duration_s,
                       processing_s, alerts_raised, max_fused_score,
                       detectors_active, calibrated_v2
                FROM analysis_runs
                ORDER BY id DESC
                LIMIT ?
                """,
                (int(limit),),
            ).fetchall()
            return [dict(r) for r in rows]
        finally:
            conn.close()

    def get_overview_kpis(self) -> dict[str, Any]:
        """Compute genuine KPI counts strictly from SQLite alerts & run logs."""
        alerts = self.store.list_alerts()
        runs = self.list_analysis_runs(limit=500)
        distinct_sources = {r["source"] for r in runs} | {a["source"] for a in alerts}
        avg_proc_s = (
            round(sum(float(r["processing_s"]) for r in runs) / len(runs), 2)
            if runs
            else None
        )
        return {
            "videos_analysed": len(distinct_sources),
            "runs_completed": len(runs),
            "potential_alerts": len(alerts),
            "violence_indicators": sum(1 for a in alerts if a["detector"] == "violence"),
            "harassment_risk_indicators": sum(1 for a in alerts if a["detector"] == "harassment_risk"),
            "crowd_risk_indicators": sum(1 for a in alerts if a["detector"] == "crowd"),
            "pending_review": sum(1 for a in alerts if a["status"] == "new"),
            "avg_processing_s": avg_proc_s,
        }


def load_evaluation_artifacts(repo_root: Path) -> dict[str, Any]:
    """Load real saved evaluation JSON/YAML summaries if present on disk."""
    results_dir = repo_root / "outputs" / "results"
    artifacts: dict[str, Any] = {}
    for key, fname in (
        ("crowd_eval", "crowd_eval.json"),
        ("crowd_eval_tuned", "crowd_eval_tuned.json"),
        ("crowd_v2_eval", "crowd_v2_eval.json"),
    ):
        p = results_dir / fname
        if p.exists():
            try:
                artifacts[key] = json.loads(p.read_text(encoding="utf-8"))
            except ValueError:
                pass
    v2_model = results_dir / "crowd_v2_model.yaml"
    if v2_model.exists():
        try:
            artifacts["crowd_v2_model"] = yaml.safe_load(v2_model.read_text(encoding="utf-8")) or {}
        except yaml.YAMLError:
            pass
    return artifacts

