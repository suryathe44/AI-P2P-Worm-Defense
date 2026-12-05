"""Interactive Plotly P2P Network Graph Visualizer for the SOC Dashboard."""

from typing import Optional
import plotly.graph_objects as go

from core.network_simulator import P2PNetworkSimulator


STATUS_COLORS = {
    "NORMAL": "#10b981",
    "SUSPICIOUS": "#f59e0b",
    "HIGH_RISK": "#ef4444",
    "ISOLATED": "#64748b",
}

STATUS_SYMBOLS = {
    "NORMAL": "circle",
    "SUSPICIOUS": "triangle-up",
    "HIGH_RISK": "hexagon",
    "ISOLATED": "x",
}


def build_network_graph(
    simulator: P2PNetworkSimulator,
    selected_node_id: Optional[str] = None,
) -> go.Figure:
    """Render an interactive dark-theme Plotly graph of the virtual P2P network."""
    positions = simulator.get_layout_positions()

    active_x, active_y = [], []
    blocked_x, blocked_y = [], []

    for u, v, data in simulator.graph.edges(data=True):
        x0, y0 = positions[u]
        x1, y1 = positions[v]
        if data.get("blocked", False):
            blocked_x.extend([x0, x1, None])
            blocked_y.extend([y0, y1, None])
        else:
            active_x.extend([x0, x1, None])
            active_y.extend([y0, y1, None])

    traces = [
        go.Scatter(
            x=active_x,
            y=active_y,
            line=dict(width=1.1, color="rgba(56, 189, 248, 0.28)"),
            hoverinfo="none",
            mode="lines",
            name="Active P2P Link",
        ),
        go.Scatter(
            x=blocked_x,
            y=blocked_y,
            line=dict(width=1.2, color="rgba(239, 68, 68, 0.45)", dash="dot"),
            hoverinfo="none",
            mode="lines",
            name="Blocked Link",
        ),
    ]

    # Group nodes by status for clean legend and distinct markers
    for status in ("NORMAL", "SUSPICIOUS", "HIGH_RISK", "ISOLATED"):
        nx_list, ny_list, texts, sizes, line_colors, line_widths = [], [], [], [], [], []
        for nid, node in simulator.nodes.items():
            if node.status != status:
                continue
            x, y = positions[nid]
            nx_list.append(x)
            ny_list.append(y)
            active_peers = len(simulator.get_active_peers(nid))
            texts.append(
                f"<b>{nid}</b> ({node.role})<br>"
                f"Status: <b>{node.status}</b><br>"
                f"Anomaly Score: {node.anomaly_score:.3f}<br>"
                f"Theoretical Risk: {node.infected_risk:.2f}<br>"
                f"Active Peers: {active_peers}<br>"
                f"Blocked Events: {node.blocked_events}"
            )
            is_selected = nid == selected_node_id
            sizes.append(22 if is_selected else (15 if node.role == "bootstrap" else 12))
            line_colors.append("#ffffff" if is_selected else "#0f172a")
            line_widths.append(3.0 if is_selected else 1.2)

        traces.append(
            go.Scatter(
                x=nx_list,
                y=ny_list,
                mode="markers",
                name=status.replace("_", " "),
                text=texts,
                hoverinfo="text",
                marker=dict(
                    symbol=STATUS_SYMBOLS[status],
                    size=sizes,
                    color=STATUS_COLORS[status],
                    line=dict(color=line_colors, width=line_widths),
                ),
            )
        )

    fig = go.Figure(data=traces)
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#0b0f17",
        plot_bgcolor="#0b0f17",
        margin=dict(l=10, r=10, t=35, b=10),
        height=490,
        title=dict(
            text="Virtual P2P Overlay Topology & Containment State",
            font=dict(size=15, color="#e2e8f0"),
        ),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.01,
            xanchor="right",
            x=1.0,
            font=dict(size=11),
        ),
        xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
        yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
        hovermode="closest",
    )
    return fig
