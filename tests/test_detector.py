"""Automated tests for Feature Extraction and AI Threat Detection Engine."""

import pytest

from core.ai_detector import AIThreatDetector
from core.feature_extractor import FEATURE_COLUMNS, extract_node_features
from core.network_simulator import P2PNetworkSimulator
from core.traffic_generator import TrafficGenerator


def test_ai_anomaly_detection_and_evaluation(tmp_path):
    tgen = TrafficGenerator(seed=42)
    df = tgen.generate_synthetic_dataset(num_samples=400, anomaly_ratio=0.15)

    detector = AIThreatDetector(
        contamination=0.15,
        n_estimators=100,
        random_state=42,
        suspicious_threshold=0.50,
        high_risk_threshold=0.70,
    )
    detector.train(df)
    assert detector.is_trained

    metrics = detector.evaluate(df)
    assert 0.0 <= metrics["precision"] <= 1.0
    assert 0.0 <= metrics["recall"] <= 1.0
    assert 0.0 <= metrics["f1_score"] <= 1.0
    assert metrics["f1_score"] > 0.65

    model_path = tmp_path / "model.joblib"
    scaler_path = tmp_path / "scaler.joblib"
    detector.save(model_path, scaler_path)

    reloaded = AIThreatDetector()
    reloaded.load(model_path, scaler_path)
    preds = reloaded.predict(df.head(10))
    assert len(preds) == 10
    assert set(preds["classification"].unique()).issubset({"NORMAL", "SUSPICIOUS", "HIGH_RISK"})


def test_suspicious_node_identification():
    sim = P2PNetworkSimulator(num_nodes=20, seed=42)
    tgen = TrafficGenerator(seed=42)
    synth_df = tgen.generate_synthetic_dataset(num_samples=500, anomaly_ratio=0.15)

    detector = AIThreatDetector(suspicious_threshold=0.50, high_risk_threshold=0.70)
    detector.train(synth_df)

    sim.inject_synthetic_anomaly("node-005", "high_risk_worm_like")
    events = tgen.generate_step_traffic(sim, step=1)
    features_df = extract_node_features(events, sim)
    assert list(features_df.columns) == ["node_id"] + FEATURE_COLUMNS

    preds = detector.predict(features_df)
    target_row = preds[preds["node_id"] == "node-005"].iloc[0]
    assert target_row["classification"] in ("SUSPICIOUS", "HIGH_RISK")
    assert target_row["anomaly_score"] >= 0.50


def test_detector_invalid_inputs():
    with pytest.raises(ValueError):
        AIThreatDetector(contamination=0.8)
    with pytest.raises(ValueError):
        AIThreatDetector(suspicious_threshold=0.8, high_risk_threshold=0.6)

    detector = AIThreatDetector()
    tgen = TrafficGenerator(seed=42)
    df = tgen.generate_synthetic_dataset(num_samples=100)
    with pytest.raises(RuntimeError):
        detector.predict(df)
