"""Feature extraction from synthetic P2P traffic events."""

from typing import Dict, List
import pandas as pd

from core.network_simulator import P2PNetworkSimulator
from core.traffic_generator import TrafficEvent


FEATURE_COLUMNS = [
    "connection_frequency",
    "unique_peers",
    "traffic_volume_kb",
    "comm_frequency",
    "unusual_pattern_score",
]


def extract_node_features(
    events: List[TrafficEvent], simulator: P2PNetworkSimulator
) -> pd.DataFrame:
    """Aggregate per-node behavioral features from a list of TrafficEvents."""
    grouped: Dict[str, List[TrafficEvent]] = {nid: [] for nid in simulator.nodes}
    for ev in events:
        if ev.source_node in grouped:
            grouped[ev.source_node].append(ev)

    rows = []
    for node_id in sorted(simulator.nodes.keys()):
        node_events = grouped[node_id]
        if not node_events:
            rows.append(
                {
                    "node_id": node_id,
                    "connection_frequency": 0.0,
                    "unique_peers": 0,
                    "traffic_volume_kb": 0.0,
                    "comm_frequency": 0.0,
                    "unusual_pattern_score": 0.0,
                }
            )
            continue

        steps_seen = len({ev.step for ev in node_events}) or 1
        total_attempts = sum(ev.connection_attempts for ev in node_events)
        unique_peers = len({ev.target_node for ev in node_events})
        total_volume = sum(ev.bytes_transferred_kb for ev in node_events)
        comm_freq = len(node_events) / steps_seen
        out_of_topo_ratio = sum(1 for ev in node_events if ev.out_of_topology) / len(node_events)
        scan_ratio = sum(1 for ev in node_events if ev.protocol == "synthetic_scan") / len(node_events)
        unusual_score = min(1.0, 0.6 * out_of_topo_ratio + 0.4 * scan_ratio)

        rows.append(
            {
                "node_id": node_id,
                "connection_frequency": round(total_attempts / steps_seen, 3),
                "unique_peers": unique_peers,
                "traffic_volume_kb": round(total_volume / steps_seen, 3),
                "comm_frequency": round(comm_freq, 3),
                "unusual_pattern_score": round(unusual_score, 4),
            }
        )

    return pd.DataFrame(rows)
