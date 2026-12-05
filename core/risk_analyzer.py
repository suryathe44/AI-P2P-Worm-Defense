"""Module C: Theoretical Worm Propagation Risk Simulation.

Models theoretical graph-based risk diffusion across virtual nodes only.
Includes a safe stop mechanism and never touches external networks.
"""

from collections import deque
from typing import Any, Dict, List, Set, Tuple
import numpy as np

from core.network_simulator import P2PNetworkSimulator


class WormRiskAnalyzer:
    """Simulates theoretical P2P propagation risk and containment effectiveness."""

    def __init__(
        self,
        base_spread_probability: float = 0.22,
        detection_dampening_factor: float = 0.85,
        max_theoretical_hops: int = 6,
        seed: int = 42,
    ) -> None:
        if not 0.0 <= base_spread_probability <= 1.0:
            raise ValueError("base_spread_probability must be in [0.0, 1.0].")
        if not 0.0 <= detection_dampening_factor <= 1.0:
            raise ValueError("detection_dampening_factor must be in [0.0, 1.0].")

        self.base_spread_probability = base_spread_probability
        self.detection_dampening_factor = detection_dampening_factor
        self.max_theoretical_hops = max_theoretical_hops
        self.rng = np.random.default_rng(seed)
        self.stopped: bool = False

    def safe_stop(self) -> None:
        """Immediately halt any further theoretical propagation steps."""
        self.stopped = True

    def reset_stop(self) -> None:
        """Re-enable theoretical risk simulation."""
        self.stopped = False

    def step_risk_propagation(
        self, simulator: P2PNetworkSimulator, ai_defense_active: bool = True
    ) -> Dict[str, Any]:
        """Advance one step of theoretical risk diffusion across active virtual edges."""
        if self.stopped:
            return {
                "halted": True,
                "newly_exposed_nodes": [],
                "effective_spread_prob": 0.0,
                "mean_network_risk": self._mean_risk(simulator),
            }

        effective_prob = self.base_spread_probability
        if ai_defense_active:
            effective_prob *= 1.0 - self.detection_dampening_factor

        newly_exposed: List[str] = []
        # Snapshot current high-risk or anomalous sources
        sources = [
            nid
            for nid, node in simulator.nodes.items()
            if not node.isolated and node.infected_risk >= 0.4
        ]

        for src_id in sources:
            src_risk = simulator.nodes[src_id].infected_risk
            for peer_id in simulator.get_active_peers(src_id):
                peer = simulator.nodes[peer_id]
                if peer.isolated or peer.infected_risk >= 0.4:
                    continue
                if self.rng.random() < effective_prob * src_risk:
                    peer.infected_risk = round(min(1.0, max(peer.infected_risk, 0.45)), 3)
                    if not ai_defense_active:
                        peer.synthetic_behavior = "suspicious_probe"
                    newly_exposed.append(peer_id)

        return {
            "halted": False,
            "newly_exposed_nodes": newly_exposed,
            "effective_spread_prob": round(effective_prob, 4),
            "mean_network_risk": self._mean_risk(simulator),
        }

    def estimate_blast_radius(
        self, simulator: P2PNetworkSimulator, source_node_id: str, max_hops: int | None = None
    ) -> Dict[str, Any]:
        """Compute theoretical reachable peer count with current isolation vs uncontained."""
        simulator.get_node(source_node_id)
        hops_limit = max_hops if max_hops is not None else self.max_theoretical_hops

        uncontained_reach = self._bfs_reach(simulator, source_node_id, hops_limit, respect_isolation=False)
        contained_reach = self._bfs_reach(simulator, source_node_id, hops_limit, respect_isolation=True)

        return {
            "source_node": source_node_id,
            "max_hops": hops_limit,
            "uncontained_reachable_peers": len(uncontained_reach),
            "contained_reachable_peers": len(contained_reach),
            "risk_reduction_pct": round(
                100.0 * (1.0 - len(contained_reach) / max(1, len(uncontained_reach))), 2
            ),
        }

    @staticmethod
    def _bfs_reach(
        simulator: P2PNetworkSimulator,
        start_id: str,
        max_hops: int,
        respect_isolation: bool,
    ) -> Set[str]:
        if respect_isolation and simulator.nodes[start_id].isolated:
            return set()
        visited: Set[str] = {start_id}
        queue: deque[Tuple[str, int]] = deque([(start_id, 0)])
        while queue:
            curr, depth = queue.popleft()
            if depth >= max_hops:
                continue
            neighbors = (
                simulator.get_active_peers(curr)
                if respect_isolation
                else simulator.get_all_neighbors(curr)
            )
            for nbr in neighbors:
                if nbr not in visited:
                    visited.add(nbr)
                    queue.append((nbr, depth + 1))
        visited.discard(start_id)
        return visited

    @staticmethod
    def _mean_risk(simulator: P2PNetworkSimulator) -> float:
        if not simulator.nodes:
            return 0.0
        return round(
            float(np.mean([n.infected_risk for n in simulator.nodes.values()])), 4
        )
