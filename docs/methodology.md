# Research Methodology & AI/ML Model Explanation

## 1. Abstract
Decentralized Peer-to-Peer (P2P) networks lack central chokepoints, making rapid worm-like propagation a significant architectural risk. This project presents a safe, controlled educational simulation that models decentralized P2P overlay topologies, generates synthetic normal and anomalous behavioral telemetry, and applies unsupervised machine learning (Isolation Forest) to detect and contain worm-like behavioral anomalies before widespread theoretical propagation occurs.

## 2. Introduction & Problem Statement
In traditional client-server networks, perimeter firewalls and centralized Intrusion Detection Systems (IDS) monitor north-south traffic. In contrast, P2P overlays route traffic laterally across peer-to-peer links. If a peer exhibits worm-like scanning—rapidly contacting many unique peers, spiking connection frequency, and probing out-of-topology nodes—it can theoretically reach a large fraction of the overlay within a few hops. Detecting such behavior early without relying on static signatures requires behavioral anomaly detection.

## 3. Research Objectives
1. Simulate configurable P2P overlay topologies (Watts-Strogatz small-world, Barabási-Albert scale-free, Erdős-Rényi random) safely in memory.
2. Extract meaningful per-node behavioral features from synthetic P2P traffic.
3. Train and evaluate an unsupervised Isolation Forest anomaly detector to classify nodes as `NORMAL`, `SUSPICIOUS`, or `HIGH_RISK`.
4. Quantify theoretical blast-radius reduction when automated node isolation is applied.
5. Provide an interactive SOC dashboard with audit logging and CSV reporting.

## 4. Literature Review Outline
- **P2P Overlay Topologies**: Small-world clustering and short path lengths (Watts & Strogatz, 1998) and preferential attachment hubs (Barabási & Albert, 1999) explain why unstructured/structured P2P overlays exhibit rapid reachability.
- **Worm Propagation Modeling**: Topological scanning and hit-list propagation dynamics in decentralized networks (Staniford et al., 2002) highlight the need for automated containment.
- **Unsupervised Anomaly Detection**: Isolation Forest (Liu et al., 2008) isolates anomalies by recursively partitioning feature space, requiring fewer assumptions about anomaly distributions than density-based methods.

## 5. Methodology & Feature Engineering
At each discrete simulation step, `TrafficGenerator` emits synthetic communication events. `extract_node_features` computes five behavioral indicators per virtual node:
1. `connection_frequency`: Average connection attempts per step.
2. `unique_peers`: Distinct virtual peers contacted.
3. `traffic_volume_kb`: Synthetic data volume transferred (KB/step).
4. `comm_frequency`: Message events initiated per step.
5. `unusual_pattern_score`: Weighted ratio of out-of-topology peer probing and `synthetic_scan` protocol usage.

## 6. AI/ML Model Explanation (Isolation Forest)
The `AIThreatDetector` standardizes the five features via `StandardScaler` and trains a `scikit-learn` `IsolationForest` (`n_estimators=150`, `contamination=0.15`).
- Raw `decision_function` scores (where lower values indicate shorter average path lengths in isolation trees, i.e., anomalies) are min-max normalized and inverted into a `[0.0, 1.0]` **Anomaly Score**.
- Thresholds (`suspicious_threshold=0.52`, `high_risk_threshold=0.72` by default) map scores to `NORMAL`, `SUSPICIOUS`, and `HIGH_RISK` with calibrated confidence values.
