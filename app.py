"""Module E: Interactive Cybersecurity SOC Dashboard (Streamlit + Plotly).

Run with: streamlit run app.py
"""

from pathlib import Path
import random
import pandas as pd
import streamlit as st

from core.ai_detector import AIThreatDetector
from core.config_loader import PROJECT_ROOT, load_config
from core.feature_extractor import extract_node_features
from core.network_simulator import P2PNetworkSimulator
from core.response_engine import ResponseEngine
from core.risk_analyzer import WormRiskAnalyzer
from core.traffic_generator import TrafficGenerator
from dashboard.charts import (
    build_anomaly_score_chart,
    build_classification_donut,
    build_confusion_matrix_chart,
    build_traffic_activity_chart,
)
from dashboard.network_visualizer import build_network_graph


st.set_page_config(
    page_title="AI P2P Worm Defense SOC",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Minimal dark SOC styling
st.markdown(
    """
    <style>
    .stApp { background-color: #0b0f17; color: #e2e8f0; }
    div[data-testid="stMetric"] {
        background-color: #111827;
        border: 1px solid #1e293b;
        border-radius: 8px;
        padding: 12px 14px;
    }
    .soc-banner {
        background: linear-gradient(90deg, #0f172a 0%, #1e293b 100%);
        border-left: 4px solid #38bdf8;
        padding: 12px 18px;
        border-radius: 6px;
        margin-bottom: 14px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def init_system(
    num_nodes: int,
    topology: str,
    avg_degree: int,
    suspicious_thresh: float,
    high_risk_thresh: float,
    auto_isolate: bool,
) -> None:
    """Initialize or reset simulation, AI model, risk analyzer, and response engine."""
    cfg = load_config()
    sim_cfg = cfg["simulation"]
    traf_cfg = cfg["traffic"]
    ai_cfg = cfg["ai_detector"]
    risk_cfg = cfg["risk_propagation"]
    resp_cfg = cfg["response"]

    simulator = P2PNetworkSimulator(
        num_nodes=num_nodes,
        topology_type=topology,
        average_degree=avg_degree,
        rewire_probability=sim_cfg["rewire_probability"],
        seed=sim_cfg["seed"],
        min_nodes=sim_cfg["min_nodes"],
        max_nodes=sim_cfg["max_nodes"],
    )

    traffic_gen = TrafficGenerator(
        normal_conn_freq_mean=traf_cfg["normal_conn_freq_mean"],
        normal_conn_freq_std=traf_cfg["normal_conn_freq_std"],
        normal_traffic_volume_mean=traf_cfg["normal_traffic_volume_mean"],
        normal_traffic_volume_std=traf_cfg["normal_traffic_volume_std"],
        normal_comm_freq_mean=traf_cfg["normal_comm_freq_mean"],
        normal_comm_freq_std=traf_cfg["normal_comm_freq_std"],
        suspicious_multiplier=traf_cfg["suspicious_multiplier"],
        high_risk_multiplier=traf_cfg["high_risk_multiplier"],
        seed=sim_cfg["seed"],
    )

    dataset_path = PROJECT_ROOT / "data" / "synthetic_network_data.csv"
    synth_df = traffic_gen.generate_synthetic_dataset(
        num_samples=traf_cfg["synthetic_dataset_samples"],
        anomaly_ratio=traf_cfg["synthetic_anomaly_ratio"],
        save_path=dataset_path,
    )

    detector = AIThreatDetector(
        contamination=ai_cfg["contamination"],
        n_estimators=ai_cfg["n_estimators"],
        random_state=ai_cfg["random_state"],
        suspicious_threshold=suspicious_thresh,
        high_risk_threshold=high_risk_thresh,
    )
    detector.train(synth_df)
    detector.save(
        PROJECT_ROOT / ai_cfg["model_path"],
        PROJECT_ROOT / ai_cfg["scaler_path"],
    )
    eval_metrics = detector.evaluate(synth_df)

    risk_analyzer = WormRiskAnalyzer(
        base_spread_probability=risk_cfg["base_spread_probability"],
        detection_dampening_factor=risk_cfg["detection_dampening_factor"],
        max_theoretical_hops=risk_cfg["max_theoretical_hops"],
        seed=sim_cfg["seed"],
    )

    response_engine = ResponseEngine(
        auto_isolate_high_risk=auto_isolate,
        auto_flag_suspicious=resp_cfg["auto_flag_suspicious"],
        log_file=PROJECT_ROOT / resp_cfg["log_file"],
        retention_limit=resp_cfg["alert_retention_limit"],
    )

    st.session_state.simulator = simulator
    st.session_state.traffic_gen = traffic_gen
    st.session_state.detector = detector
    st.session_state.eval_metrics = eval_metrics
    st.session_state.risk_analyzer = risk_analyzer
    st.session_state.response_engine = response_engine
    st.session_state.step = 0
    st.session_state.history = []
    st.session_state.last_predictions = pd.DataFrame()
    st.session_state.last_features = pd.DataFrame()
    st.session_state.detected_anomalies_total = 0


def run_simulation_step(ai_defense_active: bool) -> None:
    """Execute one full simulation -> feature extraction -> AI detection -> defense cycle."""
    sim: P2PNetworkSimulator = st.session_state.simulator
    tgen: TrafficGenerator = st.session_state.traffic_gen
    det: AIThreatDetector = st.session_state.detector
    risk: WormRiskAnalyzer = st.session_state.risk_analyzer
    resp: ResponseEngine = st.session_state.response_engine

    st.session_state.step += 1
    step = st.session_state.step

    events = tgen.generate_step_traffic(sim, step)
    features_df = extract_node_features(events, sim)
    preds_df = det.predict(features_df)
    alerts = resp.process_detections(sim, preds_df, step)
    risk_result = risk.step_risk_propagation(sim, ai_defense_active=ai_defense_active)

    normal_vol = sum(e.bytes_transferred_kb for e in events if e.synthetic_label == "normal" and not e.blocked)
    anom_vol = sum(e.bytes_transferred_kb for e in events if e.synthetic_label != "normal" and not e.blocked)
    blocked_cnt = sum(1 for e in events if e.blocked)
    detected_cnt = int((preds_df["is_anomaly"] == 1).sum())

    st.session_state.detected_anomalies_total += detected_cnt
    st.session_state.last_features = features_df
    st.session_state.last_predictions = preds_df
    st.session_state.history.append(
        {
            "step": step,
            "normal_volume_kb": round(normal_vol, 2),
            "anomalous_volume_kb": round(anom_vol, 2),
            "blocked_count": blocked_cnt,
            "detected_anomalies": detected_cnt,
            "alerts_generated": len(alerts),
            "mean_network_risk": risk_result["mean_network_risk"],
        }
    )


cfg = load_config()
if "simulator" not in st.session_state:
    init_system(
        num_nodes=cfg["simulation"]["default_num_nodes"],
        topology=cfg["simulation"]["topology_type"],
        avg_degree=cfg["simulation"]["average_degree"],
        suspicious_thresh=cfg["ai_detector"]["suspicious_threshold"],
        high_risk_thresh=cfg["ai_detector"]["high_risk_threshold"],
        auto_isolate=cfg["response"]["auto_isolate_high_risk"],
    )

# ---------------- Sidebar Controls ----------------
with st.sidebar:
    st.header("⚙️ Simulation & SOC Controls")

    with st.expander("🌐 Network Topology", expanded=True):
        num_nodes = st.slider("Virtual Nodes", 10, 120, cfg["simulation"]["default_num_nodes"], step=5)
        topology = st.selectbox("Overlay Topology", ["watts_strogatz", "barabasi_albert", "erdos_renyi"])
        avg_degree = st.slider("Average Peer Degree", 2, 10, cfg["simulation"]["average_degree"])
        if st.button("🔄 Rebuild Virtual Network", use_container_width=True):
            init_system(
                num_nodes,
                topology,
                avg_degree,
                cfg["ai_detector"]["suspicious_threshold"],
                cfg["ai_detector"]["high_risk_threshold"],
                cfg["response"]["auto_isolate_high_risk"],
            )
            st.rerun()

    with st.expander("🛡️ AI Defense Policy", expanded=True):
        auto_isolate = st.toggle(
            "Auto-Isolate High-Risk Nodes",
            value=st.session_state.response_engine.auto_isolate_high_risk,
        )
        st.session_state.response_engine.auto_isolate_high_risk = auto_isolate

        ai_dampening = st.toggle("AI Risk Dampening Active", value=True)
        susp_th = st.slider(
            "Suspicious Threshold", 0.30, 0.70, float(st.session_state.detector.suspicious_threshold), 0.02
        )
        high_th = st.slider(
            "High-Risk Threshold", 0.55, 0.95, float(st.session_state.detector.high_risk_threshold), 0.02
        )
        if high_th > susp_th:
            st.session_state.detector.suspicious_threshold = susp_th
            st.session_state.detector.high_risk_threshold = high_th

    with st.expander("🧪 Synthetic Threat Injection", expanded=True):
        node_ids = sorted(st.session_state.simulator.nodes.keys())
        inject_target = st.selectbox("Target Virtual Node", ["Random Non-Isolated"] + node_ids)
        inject_type = st.selectbox("Synthetic Behavior", ["high_risk_worm_like", "suspicious_probe"])
        if st.button("⚡ Inject Synthetic Anomaly", use_container_width=True):
            if inject_target == "Random Non-Isolated":
                candidates = [nid for nid, n in st.session_state.simulator.nodes.items() if not n.isolated]
                chosen = random.choice(candidates) if candidates else node_ids[0]
            else:
                chosen = inject_target
            st.session_state.simulator.inject_synthetic_anomaly(chosen, inject_type)
            st.session_state.response_engine.log_custom_event(
                step=st.session_state.step,
                node_id=chosen,
                severity="WARNING",
                classification="SYNTHETIC_INJECTION",
                action="ANOMALY_INJECTED",
                anomaly_score=0.0,
                confidence=1.0,
                reason=f"Operator injected synthetic '{inject_type}' telemetry.",
            )
            st.toast(f"Injected {inject_type} on {chosen}")

    st.divider()
    col_s1, col_s2 = st.columns(2)
    if col_s1.button("▶️ +1 Step", use_container_width=True, type="primary"):
        run_simulation_step(ai_dampening)
    if col_s2.button("⏩ +5 Steps", use_container_width=True):
        for _ in range(5):
            run_simulation_step(ai_dampening)

    risk_analyzer: WormRiskAnalyzer = st.session_state.risk_analyzer
    if risk_analyzer.stopped:
        if st.button("🟢 Resume Risk Sim", use_container_width=True):
            risk_analyzer.reset_stop()
            st.rerun()
    else:
        if st.button("🛑 Safe Stop Risk Sim", use_container_width=True):
            risk_analyzer.safe_stop()
            st.rerun()

# ---------------- Header Banner ----------------
sim: P2PNetworkSimulator = st.session_state.simulator
summary = sim.get_network_summary()
risk_status = "HALTED (SAFE STOP)" if st.session_state.risk_analyzer.stopped else "ACTIVE"

st.markdown(
    f"""
    <div class="soc-banner">
        <h3 style="margin:0;color:#f8fafc;">🛡️ AI-Based Detection & Prevention of P2P Network Worm Propagation</h3>
        <span style="color:#94a3b8;font-size:0.9rem;">
            Defensive Educational Simulation &nbsp;|&nbsp; Step: <b>{st.session_state.step}</b>
            &nbsp;|&nbsp; Risk Propagation: <b>{risk_status}</b>
            &nbsp;|&nbsp; Auto-Isolation: <b>{"ON" if st.session_state.response_engine.auto_isolate_high_risk else "OFF"}</b>
        </span>
    </div>
    """,
    unsafe_allow_html=True,
)

# ---------------- KPI Row ----------------
k1, k2, k3, k4, k5, k6, k7, k8 = st.columns(8)
k1.metric("Virtual Nodes", summary["total_nodes"])
k2.metric("Active Links", summary["active_connections"])
k3.metric("Normal Nodes", summary["normal_nodes"])
k4.metric("Suspicious", summary["suspicious_nodes"])
k5.metric("High-Risk", summary["high_risk_nodes"])
k6.metric("Isolated", summary["isolated_nodes"])
k7.metric("Detected Anomalies", st.session_state.detected_anomalies_total)
k8.metric("Blocked Events", summary["blocked_events"])

# ---------------- Main Tabs ----------------
tab1, tab2, tab3, tab4 = st.tabs(
    [
        "🌐 Network & Traffic Overview",
        "🧠 AI Threat Detection",
        "🔍 Node Investigation & Containment",
        "📜 Security Timeline & Reports",
    ]
)

with tab1:
    c_left, c_right = st.columns([1.7, 1.0])
    with c_left:
        selected_highlight = st.session_state.get("inspected_node", None)
        st.plotly_chart(build_network_graph(sim, selected_highlight), use_container_width=True)
    with c_right:
        st.plotly_chart(build_classification_donut(summary), use_container_width=True)
        hist_df = pd.DataFrame(st.session_state.history)
        st.plotly_chart(build_traffic_activity_chart(hist_df), use_container_width=True)

with tab2:
    preds_df: pd.DataFrame = st.session_state.last_predictions
    feats_df: pd.DataFrame = st.session_state.last_features
    st.plotly_chart(
        build_anomaly_score_chart(
            preds_df,
            st.session_state.detector.suspicious_threshold,
            st.session_state.detector.high_risk_threshold,
        ),
        use_container_width=True,
    )

    col_m1, col_m2 = st.columns([1.2, 1.0])
    with col_m1:
        st.subheader("Live Node Behavioral Telemetry & AI Classification")
        if not preds_df.empty and not feats_df.empty:
            merged = feats_df.merge(preds_df, on="node_id")
            st.dataframe(merged.sort_values("anomaly_score", ascending=False), use_container_width=True, height=300)
        else:
            st.info("Click '+1 Step' in the sidebar to generate synthetic traffic and run AI detection.")
    with col_m2:
        st.subheader("Synthetic Dataset Model Evaluation")
        ev = st.session_state.eval_metrics
        m1, m2, m3 = st.columns(3)
        m1.metric("Precision", f"{ev['precision']:.3f}")
        m2.metric("Recall", f"{ev['recall']:.3f}")
        m3.metric("F1-Score", f"{ev['f1_score']:.3f}")
        st.plotly_chart(build_confusion_matrix_chart(ev["confusion_matrix"]), use_container_width=True)

with tab3:
    st.subheader("Node Investigation & Manual Containment Panel")
    node_choice = st.selectbox("Select Virtual Node to Inspect", sorted(sim.nodes.keys()), key="inspected_node")
    node_obj = sim.get_node(node_choice)
    blast = st.session_state.risk_analyzer.estimate_blast_radius(sim, node_choice)

    nc1, nc2, nc3, nc4 = st.columns(4)
    nc1.metric("Status", node_obj.status)
    nc2.metric("Anomaly Score", f"{node_obj.anomaly_score:.3f}")
    nc3.metric("Theoretical Risk", f"{node_obj.infected_risk:.2f}")
    nc4.metric("Blocked Events", node_obj.blocked_events)

    st.markdown(
        f"**Role:** `{node_obj.role}` &nbsp;|&nbsp; "
        f"**Active Peers:** `{len(sim.get_active_peers(node_choice))}` &nbsp;|&nbsp; "
        f"**Uncontained Reach ({blast['max_hops']} hops):** `{blast['uncontained_reachable_peers']}` peers &nbsp;|&nbsp; "
        f"**Contained Reach:** `{blast['contained_reachable_peers']}` peers "
        f"(**{blast['risk_reduction_pct']}% risk reduction**)"
    )

    b1, b2, _ = st.columns([1, 1, 3])
    if b1.button("🔒 Isolate Virtual Node", disabled=node_obj.isolated, use_container_width=True):
        st.session_state.response_engine.manual_isolate(sim, node_choice, st.session_state.step)
        st.rerun()
    if b2.button("🔓 Restore Virtual Node", disabled=not node_obj.isolated, use_container_width=True):
        st.session_state.response_engine.restore_node(sim, node_choice, st.session_state.step)
        st.rerun()

    st.write("**Connected Topological Neighbors:**", ", ".join(sim.get_all_neighbors(node_choice)) or "None")

with tab4:
    st.subheader("Security Event Timeline & Audit Log")
    events_df = st.session_state.response_engine.export_events_dataframe()

    col_f1, col_f2 = st.columns([2, 1])
    with col_f1:
        severity_filter = st.multiselect(
            "Filter by Severity", ["CRITICAL", "WARNING", "INFO"], default=["CRITICAL", "WARNING", "INFO"]
        )
    with col_f2:
        csv_bytes = events_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="📥 Download CSV Security Report",
            data=csv_bytes,
            file_name="p2p_security_report.csv",
            mime="text/csv",
            use_container_width=True,
        )

    if not events_df.empty:
        filtered = events_df[events_df["severity"].isin(severity_filter)].iloc[::-1]
        st.dataframe(filtered, use_container_width=True, height=380)
    else:
        st.info("No security events recorded yet. Inject a synthetic anomaly or run simulation steps.")
