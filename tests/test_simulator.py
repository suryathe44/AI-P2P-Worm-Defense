"""Automated tests for P2P Network Simulator and Synthetic Traffic Generator."""

import pytest

from core.network_simulator import P2PNetworkSimulator
from core.traffic_generator import TrafficGenerator


def test_virtual_node_creation():
    sim = P2PNetworkSimulator(num_nodes=15, topology_type="watts_strogatz", seed=42)
    assert len(sim.nodes) == 15
    assert sim.graph.number_of_nodes() == 15
    assert "node-000" in sim.nodes
    assert sim.nodes["node-000"].status == "NORMAL"


def test_invalid_simulator_inputs():
    with pytest.raises(ValueError):
        P2PNetworkSimulator(num_nodes=2, min_nodes=5)
    with pytest.raises(ValueError):
        P2PNetworkSimulator(num_nodes=10, topology_type="invalid_topology")
    with pytest.raises(ValueError):
        P2PNetworkSimulator(num_nodes=10, average_degree=0)


def test_p2p_connection_simulation():
    sim = P2PNetworkSimulator(num_nodes=10, topology_type="erdos_renyi", seed=7)
    assert sim.graph.number_of_edges() >= 9
    peers = sim.get_active_peers("node-000")
    assert len(peers) >= 1

    with pytest.raises(ValueError):
        sim.add_virtual_connection("node-000", "node-000")
    with pytest.raises(KeyError):
        sim.get_node("node-999")


def test_synthetic_traffic_generation():
    sim = P2PNetworkSimulator(num_nodes=12, seed=42)
    sim.inject_synthetic_anomaly("node-003", "high_risk_worm_like")
    tgen = TrafficGenerator(seed=42)
    events = tgen.generate_step_traffic(sim, step=1)

    assert len(events) > 0
    anom_events = [e for e in events if e.source_node == "node-003"]
    assert len(anom_events) >= 3
    assert any(e.protocol == "synthetic_scan" for e in anom_events)

    with pytest.raises(ValueError):
        tgen.generate_step_traffic(sim, step=-1)


def test_synthetic_dataset_generation(tmp_path):
    tgen = TrafficGenerator(seed=42)
    out_csv = tmp_path / "synth.csv"
    df = tgen.generate_synthetic_dataset(num_samples=200, anomaly_ratio=0.2, save_path=out_csv)

    assert len(df) == 200
    assert out_csv.exists()
    assert set(df["label"].unique()).issuperset({"NORMAL", "SUSPICIOUS", "HIGH_RISK"})

    with pytest.raises(ValueError):
        tgen.generate_synthetic_dataset(num_samples=10)
