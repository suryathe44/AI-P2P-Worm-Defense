"""Module A (cont.): Synthetic P2P Traffic & Dataset Generator.

Generates synthetic telemetry events in-memory and labeled synthetic datasets
for training and evaluating the AI anomaly detector.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional
import numpy as np
import pandas as pd

from core.network_simulator import P2PNetworkSimulator


PROTOCOLS = ("p2p_gossip", "dht_lookup", "chunk_sync", "synthetic_scan")


@dataclass
class TrafficEvent:
    """Single synthetic communication event between two virtual nodes."""

    step: int
    source_node: str
    target_node: str
    bytes_transferred_kb: float
    connection_attempts: int
    protocol: str
    out_of_topology: bool
    blocked: bool
    synthetic_label: str  # "normal", "suspicious", or "high_risk"


class TrafficGenerator:
    """Generates normal and synthetic anomalous P2P traffic."""

    def __init__(
        self,
        normal_conn_freq_mean: float = 4.5,
        normal_conn_freq_std: float = 1.5,
        normal_traffic_volume_mean: float = 120.0,
        normal_traffic_volume_std: float = 35.0,
        normal_comm_freq_mean: float = 8.0,
        normal_comm_freq_std: float = 2.5,
        suspicious_multiplier: float = 2.5,
        high_risk_multiplier: float = 5.0,
        seed: int = 42,
    ) -> None:
        self.normal_conn_freq_mean = normal_conn_freq_mean
        self.normal_conn_freq_std = normal_conn_freq_std
        self.normal_traffic_volume_mean = normal_traffic_volume_mean
        self.normal_traffic_volume_std = normal_traffic_volume_std
        self.normal_comm_freq_mean = normal_comm_freq_mean
        self.normal_comm_freq_std = normal_comm_freq_std
        self.suspicious_multiplier = suspicious_multiplier
        self.high_risk_multiplier = high_risk_multiplier
        self.rng = np.random.default_rng(seed)

    def generate_step_traffic(
        self, simulator: P2PNetworkSimulator, step: int
    ) -> List[TrafficEvent]:
        """Simulate one discrete time step of decentralized P2P communication."""
        if step < 0:
            raise ValueError("Simulation step must be non-negative.")

        events: List[TrafficEvent] = []
        all_node_ids = list(simulator.nodes.keys())

        for node_id, node in simulator.nodes.items():
            neighbors = simulator.get_all_neighbors(node_id)
            if not neighbors:
                continue

            if node.isolated:
                # Isolated nodes may still attempt synthetic outbound traffic, which gets blocked
                if node.synthetic_behavior != "normal" or self.rng.random() < 0.2:
                    target = str(self.rng.choice(neighbors))
                    node.blocked_events += 1
                    events.append(
                        TrafficEvent(
                            step=step,
                            source_node=node_id,
                            target_node=target,
                            bytes_transferred_kb=0.0,
                            connection_attempts=1,
                            protocol="synthetic_scan" if node.synthetic_behavior != "normal" else "p2p_gossip",
                            out_of_topology=False,
                            blocked=True,
                            synthetic_label=node.synthetic_behavior.replace("_probe", "").replace("_worm_like", ""),
                        )
                    )
                continue

            behavior = node.synthetic_behavior
            if behavior == "normal":
                num_msgs = max(1, int(self.rng.normal(2.5, 1.0)))
                for _ in range(num_msgs):
                    target = str(self.rng.choice(neighbors))
                    target_isolated = simulator.nodes[target].isolated
                    vol = max(10.0, float(self.rng.normal(self.normal_traffic_volume_mean / 2.5, self.normal_traffic_volume_std / 2.0)))
                    attempts = max(1, int(self.rng.normal(self.normal_conn_freq_mean / 2.5, 0.8)))
                    proto = str(self.rng.choice(PROTOCOLS[:3]))
                    if target_isolated:
                        node.blocked_events += 1
                    events.append(
                        TrafficEvent(
                            step=step,
                            source_node=node_id,
                            target_node=target,
                            bytes_transferred_kb=0.0 if target_isolated else round(vol, 2),
                            connection_attempts=attempts,
                            protocol=proto,
                            out_of_topology=False,
                            blocked=target_isolated,
                            synthetic_label="normal",
                        )
                    )
            else:
                mult = (
                    self.high_risk_multiplier
                    if behavior == "high_risk_worm_like"
                    else self.suspicious_multiplier
                )
                label = "high_risk" if behavior == "high_risk_worm_like" else "suspicious"
                num_msgs = max(3, int(self.rng.normal(3.0 * mult, 1.5)))
                non_neighbors = [n for n in all_node_ids if n != node_id and n not in neighbors]

                for _ in range(num_msgs):
                    # Worm-like synthetic behavior probes both neighbors and random overlay peers
                    use_non_neighbor = bool(non_neighbors) and (
                        self.rng.random() < (0.65 if behavior == "high_risk_worm_like" else 0.35)
                    )
                    target = str(
                        self.rng.choice(non_neighbors if use_non_neighbor else neighbors)
                    )
                    target_isolated = simulator.nodes[target].isolated
                    vol = max(
                        30.0,
                        float(
                            self.rng.normal(
                                (self.normal_traffic_volume_mean * mult) / 3.0,
                                self.normal_traffic_volume_std,
                            )
                        ),
                    )
                    attempts = max(2, int(self.rng.normal(self.normal_conn_freq_mean * mult / 2.0, 2.0)))
                    if target_isolated:
                        node.blocked_events += 1
                    events.append(
                        TrafficEvent(
                            step=step,
                            source_node=node_id,
                            target_node=target,
                            bytes_transferred_kb=0.0 if target_isolated else round(vol, 2),
                            connection_attempts=attempts,
                            protocol="synthetic_scan",
                            out_of_topology=use_non_neighbor,
                            blocked=target_isolated,
                            synthetic_label=label,
                        )
                    )

        return events

    def generate_synthetic_dataset(
        self,
        num_samples: int = 1200,
        anomaly_ratio: float = 0.15,
        save_path: Optional[Path] = None,
    ) -> pd.DataFrame:
        """Generate a labeled synthetic feature dataset for model training & evaluation."""
        if num_samples < 50:
            raise ValueError("num_samples must be at least 50.")
        if not 0.0 < anomaly_ratio < 0.5:
            raise ValueError("anomaly_ratio must be strictly between 0.0 and 0.5.")

        n_anomalies = int(num_samples * anomaly_ratio)
        n_high_risk = n_anomalies // 2
        n_suspicious = n_anomalies - n_high_risk
        n_normal = num_samples - n_anomalies

        records: List[Dict[str, float | str | int]] = []

        for _ in range(n_normal):
            records.append(
                {
                    "connection_frequency": max(1.0, float(self.rng.normal(self.normal_conn_freq_mean, self.normal_conn_freq_std))),
                    "unique_peers": max(1, int(self.rng.normal(3.0, 1.0))),
                    "traffic_volume_kb": max(15.0, float(self.rng.normal(self.normal_traffic_volume_mean, self.normal_traffic_volume_std))),
                    "comm_frequency": max(1.0, float(self.rng.normal(self.normal_comm_freq_mean, self.normal_comm_freq_std))),
                    "unusual_pattern_score": float(np.clip(self.rng.beta(1.2, 8.0), 0.0, 1.0)),
                    "label": "NORMAL",
                    "is_anomaly": 0,
                }
            )

        for _ in range(n_suspicious):
            m = self.suspicious_multiplier
            records.append(
                {
                    "connection_frequency": max(4.0, float(self.rng.normal(self.normal_conn_freq_mean * m, 2.5))),
                    "unique_peers": max(3, int(self.rng.normal(6.5, 1.8))),
                    "traffic_volume_kb": max(80.0, float(self.rng.normal(self.normal_traffic_volume_mean * m, 50.0))),
                    "comm_frequency": max(5.0, float(self.rng.normal(self.normal_comm_freq_mean * m, 3.5))),
                    "unusual_pattern_score": float(np.clip(self.rng.normal(0.55, 0.12), 0.15, 1.0)),
                    "label": "SUSPICIOUS",
                    "is_anomaly": 1,
                }
            )

        for _ in range(n_high_risk):
            m = self.high_risk_multiplier
            records.append(
                {
                    "connection_frequency": max(10.0, float(self.rng.normal(self.normal_conn_freq_mean * m, 4.0))),
                    "unique_peers": max(6, int(self.rng.normal(12.0, 3.0))),
                    "traffic_volume_kb": max(200.0, float(self.rng.normal(self.normal_traffic_volume_mean * m, 90.0))),
                    "comm_frequency": max(12.0, float(self.rng.normal(self.normal_comm_freq_mean * m, 6.0))),
                    "unusual_pattern_score": float(np.clip(self.rng.normal(0.85, 0.08), 0.45, 1.0)),
                    "label": "HIGH_RISK",
                    "is_anomaly": 1,
                }
            )

        df = pd.DataFrame(records).sample(frac=1.0, random_state=42).reset_index(drop=True)
        if save_path is not None:
            path = Path(save_path)
            path.parent.mkdir(parents=True, exist_ok=True)
            df.to_csv(path, index=False)
        return df
