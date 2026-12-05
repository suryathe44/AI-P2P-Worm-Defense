# Proposed System Architecture

## 1. Overview
The **AI-Based Detection and Prevention of Peer-to-Peer Network Worm Propagation** system is structured as a modular, strictly defensive simulation pipeline. All network nodes, overlay links, traffic events, and containment actions operate in memory without opening network sockets or interacting with external systems.

## 2. Architectural Layers

```text
+-------------------------------------------------------------------+
|                   Module E: SOC Dashboard (Streamlit + Plotly)    |
|  - KPI Telemetry   - Interactive Graph   - Investigation & CSV    |
+---------------------------------+---------------------------------+
                                  |
         +------------------------+------------------------+
         v                        v                        v
+-----------------+    +--------------------+    +------------------+
| Module A:       |    | Module B:          |    | Module D:        |
| P2P Simulator & |--->| Feature Extractor  |--->| Response Engine  |
| Traffic Gen     |    | & AI Detector      |    | & JSONL Logger   |
+--------+--------+    | (Isolation Forest) |    +--------+---------+
         |             +--------------------+             |
         |                                                |
         +------------------------+-----------------------+
                                  v
                    +----------------------------+
                    | Module C:                  |
                    | Theoretical Risk Analyzer  |
                    | (Blast Radius & Safe Stop) |
                    +----------------------------+
```

## 3. Module Responsibilities

1. **`core/network_simulator.py` (`P2PNetworkSimulator`)**:
   - Constructs virtual overlay topologies (`watts_strogatz`, `barabasi_albert`, `erdos_renyi`) using `NetworkX`.
   - Tracks per-node state (`VirtualNode`), including role, status (`NORMAL`, `SUSPICIOUS`, `HIGH_RISK`, `ISOLATED`), anomaly score, and blocked event counters.
   - Enforces virtual link blocking during node isolation and supports analyst-initiated node restoration.

2. **`core/traffic_generator.py` (`TrafficGenerator`)**:
   - Generates discrete-step synthetic P2P communication events (`p2p_gossip`, `dht_lookup`, `chunk_sync`, `synthetic_scan`).
   - Produces reproducible labeled synthetic datasets (`data/synthetic_network_data.csv`) for model training and offline evaluation.

3. **`core/feature_extractor.py` (`extract_node_features`)**:
   - Aggregates per-node behavioral telemetry: `connection_frequency`, `unique_peers`, `traffic_volume_kb`, `comm_frequency`, and `unusual_pattern_score`.

4. **`core/ai_detector.py` (`AIThreatDetector`)**:
   - Standardizes features with `StandardScaler` and scores anomalies using `IsolationForest`.
   - Normalizes raw decision scores to `[0.0, 1.0]` and classifies nodes into `NORMAL`, `SUSPICIOUS`, or `HIGH_RISK` with confidence estimates.

5. **`core/risk_analyzer.py` (`WormRiskAnalyzer`)**:
   - Models theoretical graph-based risk diffusion and computes uncontained vs. contained blast radius using Breadth-First Search (BFS).
   - Implements a `safe_stop()` kill-switch to halt theoretical propagation immediately.

6. **`core/response_engine.py` (`ResponseEngine`)**:
   - Translates AI classifications into defensive actions (`FLAGGED`, `ISOLATED`, `RESTORED`) and persists audit logs to `logs/security_events.jsonl`.

7. **`dashboard/` & `app.py`**:
   - Renders the dark SOC-style web interface with interactive Plotly network graphs, traffic charts, node inspection, and downloadable CSV security reports.
