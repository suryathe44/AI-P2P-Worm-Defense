"""Module A: Virtual Peer-to-Peer Network Simulator.

Strictly a defensive, in-memory graph simulation. Never opens real network
sockets or communicates with external devices.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
import networkx as nx
import numpy as np


VALID_TOPOLOGIES = ("watts_strogatz", "barabasi_albert", "erdos_renyi")
VALID_BEHAVIORS = ("normal", "suspicious_probe", "high_risk_worm_like")
VALID_STATUSES = ("NORMAL", "SUSPICIOUS", "HIGH_RISK", "ISOLATED")


@dataclass
class VirtualNode:
    """Represents a single virtual peer in the simulated P2P overlay."""

    node_id: str
    role: str = "peer"
    status: str = "NORMAL"
    anomaly_score: float = 0.0
    synthetic_behavior: str = "normal"
    isolated: bool = False
    infected_risk: float = 0.0
    blocked_events: int = 0
    last_updated_step: int = 0
    metadata: Dict[str, str] = field(default_factory=dict)


class P2PNetworkSimulator:
    """Manages virtual P2P nodes, overlay topology, and isolation state."""

    def __init__(
        self,
        num_nodes: int = 30,
        topology_type: str = "watts_strogatz",
        average_degree: int = 4,
        rewire_probability: float = 0.25,
        seed: int = 42,
        min_nodes: int = 5,
        max_nodes: int = 200,
    ) -> None:
        if not isinstance(num_nodes, int) or num_nodes < min_nodes or num_nodes > max_nodes:
            raise ValueError(
                f"num_nodes must be an integer between {min_nodes} and {max_nodes}, got {num_nodes}"
            )
        if topology_type not in VALID_TOPOLOGIES:
            raise ValueError(
                f"Unsupported topology_type '{topology_type}'. Choose from {VALID_TOPOLOGIES}."
            )
        if average_degree < 1:
            raise ValueError("average_degree must be >= 1.")

        self.num_nodes = num_nodes
        self.topology_type = topology_type
        self.average_degree = min(average_degree, max(1, num_nodes - 1))
        self.rewire_probability = float(np.clip(rewire_probability, 0.0, 1.0))
        self.seed = seed
        self.rng = np.random.default_rng(seed)

        self.graph: nx.Graph = nx.Graph()
        self.nodes: Dict[str, VirtualNode] = {}
        self._positions: Dict[str, Tuple[float, float]] = {}

        self._build_network()

    def _build_network(self) -> None:
        """Construct the virtual P2P graph and initialize VirtualNode objects."""
        if self.topology_type == "watts_strogatz":
            k = self.average_degree if self.average_degree % 2 == 0 else max(2, self.average_degree - 1)
            k = min(k, self.num_nodes - 1)
            raw_graph = nx.connected_watts_strogatz_graph(
                n=self.num_nodes, k=k, p=self.rewire_probability, seed=self.seed
            )
        elif self.topology_type == "barabasi_albert":
            m = max(1, min(self.average_degree // 2 or 1, self.num_nodes - 1))
            raw_graph = nx.barabasi_albert_graph(n=self.num_nodes, m=m, seed=self.seed)
        else:  # erdos_renyi
            p = min(0.8, max(0.05, self.average_degree / max(1, self.num_nodes - 1)))
            raw_graph = nx.erdos_renyi_graph(n=self.num_nodes, p=p, seed=self.seed)
            # Ensure connectivity for clean P2P simulation
            if not nx.is_connected(raw_graph):
                components = list(nx.connected_components(raw_graph))
                for i in range(len(components) - 1):
                    u = next(iter(components[i]))
                    v = next(iter(components[i + 1]))
                    raw_graph.add_edge(u, v)

        mapping = {i: f"node-{i:03d}" for i in range(self.num_nodes)}
        self.graph = nx.relabel_nodes(raw_graph, mapping)

        for idx, node_id in enumerate(sorted(self.graph.nodes())):
            role = "bootstrap" if idx < max(1, self.num_nodes // 10) else "peer"
            self.nodes[node_id] = VirtualNode(node_id=node_id, role=role)

        for u, v in self.graph.edges():
            self.graph[u][v]["blocked"] = False

        layout = nx.spring_layout(self.graph, seed=self.seed, k=0.6)
        self._positions = {nid: (float(pos[0]), float(pos[1])) for nid, pos in layout.items()}

    def get_layout_positions(self) -> Dict[str, Tuple[float, float]]:
        """Return deterministic 2D coordinates for network visualization."""
        return dict(self._positions)

    def get_node(self, node_id: str) -> VirtualNode:
        """Fetch a VirtualNode by ID, raising KeyError if unknown."""
        if node_id not in self.nodes:
            raise KeyError(f"Unknown virtual node: {node_id}")
        return self.nodes[node_id]

    def get_active_peers(self, node_id: str) -> List[str]:
        """Return non-isolated neighbors with unblocked connections."""
        self.get_node(node_id)
        if self.nodes[node_id].isolated:
            return []
        peers: List[str] = []
        for nbr in self.graph.neighbors(node_id):
            edge_data = self.graph.get_edge_data(node_id, nbr, default={})
            if not self.nodes[nbr].isolated and not edge_data.get("blocked", False):
                peers.append(nbr)
        return peers

    def get_all_neighbors(self, node_id: str) -> List[str]:
        """Return all topological neighbors regardless of isolation state."""
        self.get_node(node_id)
        return list(self.graph.neighbors(node_id))

    def add_virtual_connection(self, source_id: str, target_id: str) -> None:
        """Create a virtual P2P link between two existing nodes."""
        if source_id == target_id:
            raise ValueError("Cannot connect a virtual node to itself.")
        self.get_node(source_id)
        self.get_node(target_id)
        blocked = self.nodes[source_id].isolated or self.nodes[target_id].isolated
        self.graph.add_edge(source_id, target_id, blocked=blocked)

    def inject_synthetic_anomaly(
        self, node_id: str, behavior: str = "high_risk_worm_like"
    ) -> None:
        """Mark a virtual node to emit synthetic anomalous telemetry."""
        if behavior not in VALID_BEHAVIORS:
            raise ValueError(f"Invalid behavior '{behavior}'. Must be one of {VALID_BEHAVIORS}.")
        node = self.get_node(node_id)
        node.synthetic_behavior = behavior
        if behavior == "high_risk_worm_like":
            node.infected_risk = max(node.infected_risk, 0.85)
        elif behavior == "suspicious_probe":
            node.infected_risk = max(node.infected_risk, 0.45)

    def isolate_node(self, node_id: str) -> bool:
        """Isolate a virtual node and block all its overlay links."""
        node = self.get_node(node_id)
        if node.isolated:
            return False
        node.isolated = True
        node.status = "ISOLATED"
        for nbr in self.graph.neighbors(node_id):
            self.graph[node_id][nbr]["blocked"] = True
        return True

    def restore_node(self, node_id: str) -> bool:
        """Restore an isolated virtual node to normal operation."""
        node = self.get_node(node_id)
        if not node.isolated:
            return False
        node.isolated = False
        node.status = "NORMAL"
        node.synthetic_behavior = "normal"
        node.anomaly_score = 0.0
        node.infected_risk = 0.0
        for nbr in self.graph.neighbors(node_id):
            if not self.nodes[nbr].isolated:
                self.graph[node_id][nbr]["blocked"] = False
        return True

    def update_node_assessment(
        self, node_id: str, status: str, anomaly_score: float, step: int
    ) -> None:
        """Update AI-assessed status and anomaly score for a non-isolated node."""
        if status not in VALID_STATUSES:
            raise ValueError(f"Invalid status '{status}'.")
        node = self.get_node(node_id)
        if node.isolated:
            return
        node.status = status
        node.anomaly_score = float(np.clip(anomaly_score, 0.0, 1.0))
        node.last_updated_step = step

    def get_network_summary(self) -> Dict[str, int]:
        """Compute current node and connection counts for dashboard KPIs."""
        total_nodes = len(self.nodes)
        normal = sum(1 for n in self.nodes.values() if n.status == "NORMAL")
        suspicious = sum(1 for n in self.nodes.values() if n.status == "SUSPICIOUS")
        high_risk = sum(1 for n in self.nodes.values() if n.status == "HIGH_RISK")
        isolated = sum(1 for n in self.nodes.values() if n.isolated)

        active_conns = sum(
            1 for _, _, d in self.graph.edges(data=True) if not d.get("blocked", False)
        )
        blocked_conns = sum(
            1 for _, _, d in self.graph.edges(data=True) if d.get("blocked", False)
        )
        total_blocked_events = sum(n.blocked_events for n in self.nodes.values())

        return {
            "total_nodes": total_nodes,
            "active_connections": active_conns,
            "blocked_connections": blocked_conns,
            "normal_nodes": normal,
            "suspicious_nodes": suspicious,
            "high_risk_nodes": high_risk,
            "isolated_nodes": isolated,
            "blocked_events": total_blocked_events,
        }
