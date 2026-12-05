"""Automated tests for Defensive Response, Isolation, Logging, and Risk Analyzer."""

import json
import pandas as pd
import pytest

from core.network_simulator import P2PNetworkSimulator
from core.response_engine import ResponseEngine
from core.risk_analyzer import WormRiskAnalyzer


def test_simulated_node_isolation_and_restoration(tmp_path):
    sim = P2PNetworkSimulator(num_nodes=12, seed=42)
    log_file = tmp_path / "security_events.jsonl"
    resp = ResponseEngine(auto_isolate_high_risk=True, log_file=log_file)

    preds = pd.DataFrame(
        [
            {"node_id": "node-002", "anomaly_score": 0.91, "classification": "HIGH_RISK", "confidence": 0.95},
            {"node_id": "node-004", "anomaly_score": 0.60, "classification": "SUSPICIOUS", "confidence": 0.72},
            {"node_id": "node-001", "anomaly_score": 0.12, "classification": "NORMAL", "confidence": 0.90},
        ]
    )

    alerts = resp.process_detections(sim, preds, step=1)
    assert len(alerts) == 2
    assert sim.get_node("node-002").isolated is True
    assert sim.get_node("node-002").status == "ISOLATED"
    assert sim.get_active_peers("node-002") == []
    assert sim.get_node("node-004").status == "SUSPICIOUS"

    # Verify JSONL event logging
    assert log_file.exists()
    lines = log_file.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 2
    first_record = json.loads(lines[0])
    assert first_record["action"] == "ISOLATED"

    # Verify restoration
    restored = resp.restore_node(sim, "node-002", step=2)
    assert restored is True
    assert sim.get_node("node-002").isolated is False
    assert sim.get_node("node-002").status == "NORMAL"
    assert len(sim.get_active_peers("node-002")) > 0


def test_risk_analyzer_safe_stop_and_blast_radius():
    sim = P2PNetworkSimulator(num_nodes=15, seed=42)
    sim.inject_synthetic_anomaly("node-000", "high_risk_worm_like")
    analyzer = WormRiskAnalyzer(base_spread_probability=0.5, detection_dampening_factor=0.0)

    blast_before = analyzer.estimate_blast_radius(sim, "node-000", max_hops=3)
    assert blast_before["uncontained_reachable_peers"] > 0

    sim.isolate_node("node-000")
    blast_after = analyzer.estimate_blast_radius(sim, "node-000", max_hops=3)
    assert blast_after["contained_reachable_peers"] == 0
    assert blast_after["risk_reduction_pct"] == 100.0

    analyzer.safe_stop()
    halted_res = analyzer.step_risk_propagation(sim, ai_defense_active=False)
    assert halted_res["halted"] is True
    assert halted_res["newly_exposed_nodes"] == []


def test_response_invalid_dataframe():
    sim = P2PNetworkSimulator(num_nodes=8, seed=42)
    resp = ResponseEngine()
    bad_df = pd.DataFrame([{"node_id": "node-000"}])
    with pytest.raises(ValueError):
        resp.process_detections(sim, bad_df, step=1)
