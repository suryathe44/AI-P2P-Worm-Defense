"""Module D: Defensive Response & Security Event Logging Engine."""

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Dict, List, Optional
import pandas as pd

from core.network_simulator import P2PNetworkSimulator


@dataclass
class SecurityEvent:
    """Immutable record of an automated or manual security decision."""

    timestamp: str
    step: int
    node_id: str
    severity: str  # "INFO", "WARNING", "CRITICAL"
    classification: str
    action: str  # "FLAGGED", "ISOLATED", "RESTORED", "ANOMALY_INJECTED", "BLOCKED_TRAFFIC"
    anomaly_score: float
    confidence: float
    reason: str


class ResponseEngine:
    """Evaluates AI detections, isolates high-risk nodes, and logs all decisions."""

    def __init__(
        self,
        auto_isolate_high_risk: bool = True,
        auto_flag_suspicious: bool = True,
        log_file: Optional[Path] = None,
        retention_limit: int = 1000,
    ) -> None:
        self.auto_isolate_high_risk = auto_isolate_high_risk
        self.auto_flag_suspicious = auto_flag_suspicious
        self.log_file = Path(log_file) if log_file else None
        self.retention_limit = max(50, retention_limit)
        self.events: List[SecurityEvent] = []

    def _record_event(self, event: SecurityEvent) -> None:
        self.events.append(event)
        if len(self.events) > self.retention_limit:
            self.events = self.events[-self.retention_limit :]

        if self.log_file is not None:
            self.log_file.parent.mkdir(parents=True, exist_ok=True)
            with self.log_file.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(asdict(event)) + "\n")

    @staticmethod
    def _now_iso() -> str:
        return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    def process_detections(
        self,
        simulator: P2PNetworkSimulator,
        predictions_df: pd.DataFrame,
        step: int,
    ) -> List[SecurityEvent]:
        """Apply AI predictions to simulator nodes and execute defensive containment."""
        required_cols = {"node_id", "anomaly_score", "classification", "confidence"}
        if not required_cols.issubset(set(predictions_df.columns)):
            missing = required_cols - set(predictions_df.columns)
            raise ValueError(f"predictions_df missing required columns: {missing}")

        step_alerts: List[SecurityEvent] = []

        for _, row in predictions_df.iterrows():
            node_id = str(row["node_id"])
            score = float(row["anomaly_score"])
            classification = str(row["classification"])
            confidence = float(row["confidence"])

            node = simulator.get_node(node_id)
            if node.isolated:
                continue

            simulator.update_node_assessment(
                node_id=node_id,
                status=classification,
                anomaly_score=score,
                step=step,
            )

            if classification == "HIGH_RISK":
                if self.auto_isolate_high_risk:
                    isolated = simulator.isolate_node(node_id)
                    if isolated:
                        ev = SecurityEvent(
                            timestamp=self._now_iso(),
                            step=step,
                            node_id=node_id,
                            severity="CRITICAL",
                            classification=classification,
                            action="ISOLATED",
                            anomaly_score=score,
                            confidence=confidence,
                            reason=f"High-risk worm-like behavioral anomaly (score={score:.3f}); node quarantined.",
                        )
                        self._record_event(ev)
                        step_alerts.append(ev)
                else:
                    ev = SecurityEvent(
                        timestamp=self._now_iso(),
                        step=step,
                        node_id=node_id,
                        severity="CRITICAL",
                        classification=classification,
                        action="FLAGGED",
                        anomaly_score=score,
                        confidence=confidence,
                        reason=f"High-risk anomaly detected (score={score:.3f}); auto-isolation disabled.",
                    )
                    self._record_event(ev)
                    step_alerts.append(ev)

            elif classification == "SUSPICIOUS" and self.auto_flag_suspicious:
                ev = SecurityEvent(
                    timestamp=self._now_iso(),
                    step=step,
                    node_id=node_id,
                    severity="WARNING",
                    classification=classification,
                    action="FLAGGED",
                    anomaly_score=score,
                    confidence=confidence,
                    reason=f"Suspicious peer-scanning or traffic spike detected (score={score:.3f}).",
                )
                self._record_event(ev)
                step_alerts.append(ev)

        return step_alerts

    def manual_isolate(
        self, simulator: P2PNetworkSimulator, node_id: str, step: int, reason: str = "Manual SOC analyst quarantine"
    ) -> bool:
        """Manually isolate a virtual node and log the action."""
        node = simulator.get_node(node_id)
        if simulator.isolate_node(node_id):
            self._record_event(
                SecurityEvent(
                    timestamp=self._now_iso(),
                    step=step,
                    node_id=node_id,
                    severity="CRITICAL",
                    classification=node.status,
                    action="ISOLATED",
                    anomaly_score=node.anomaly_score,
                    confidence=1.0,
                    reason=reason,
                )
            )
            return True
        return False

    def restore_node(
        self, simulator: P2PNetworkSimulator, node_id: str, step: int, reason: str = "SOC analyst verified and restored node"
    ) -> bool:
        """Restore an isolated virtual node back to NORMAL and log the decision."""
        if simulator.restore_node(node_id):
            self._record_event(
                SecurityEvent(
                    timestamp=self._now_iso(),
                    step=step,
                    node_id=node_id,
                    severity="INFO",
                    classification="NORMAL",
                    action="RESTORED",
                    anomaly_score=0.0,
                    confidence=1.0,
                    reason=reason,
                )
            )
            return True
        return False

    def log_custom_event(
        self,
        step: int,
        node_id: str,
        severity: str,
        classification: str,
        action: str,
        anomaly_score: float,
        confidence: float,
        reason: str,
    ) -> None:
        """Record a custom simulation or security event."""
        self._record_event(
            SecurityEvent(
                timestamp=self._now_iso(),
                step=step,
                node_id=node_id,
                severity=severity,
                classification=classification,
                action=action,
                anomaly_score=anomaly_score,
                confidence=confidence,
                reason=reason,
            )
        )

    def get_recent_events(self, limit: int = 50) -> List[Dict]:
        """Return recent security events newest-first."""
        return [asdict(ev) for ev in reversed(self.events[-limit:])]

    def export_events_dataframe(self) -> pd.DataFrame:
        """Export all recorded security decisions as a pandas DataFrame for CSV download."""
        if not self.events:
            return pd.DataFrame(
                columns=[
                    "timestamp",
                    "step",
                    "node_id",
                    "severity",
                    "classification",
                    "action",
                    "anomaly_score",
                    "confidence",
                    "reason",
                ]
            )
        return pd.DataFrame([asdict(ev) for ev in self.events])
