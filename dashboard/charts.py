"""Plotly charts for traffic telemetry, AI anomaly scores, and model evaluation."""

from typing import Dict, List
import pandas as pd
import plotly.graph_objects as go


def build_traffic_activity_chart(history_df: pd.DataFrame) -> go.Figure:
    """Plot normal vs anomalous/blocked synthetic traffic volume over simulation steps."""
    fig = go.Figure()
    if history_df.empty:
        fig.update_layout(
            template="plotly_dark",
            paper_bgcolor="#0b0f17",
            plot_bgcolor="#0b0f17",
            height=300,
            title="Traffic Activity Over Simulation Steps (No Steps Yet)",
        )
        return fig

    fig.add_trace(
        go.Scatter(
            x=history_df["step"],
            y=history_df["normal_volume_kb"],
            mode="lines+markers",
            name="Normal Traffic (KB)",
            line=dict(color="#10b981", width=2),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=history_df["step"],
            y=history_df["anomalous_volume_kb"],
            mode="lines+markers",
            name="Anomalous Traffic (KB)",
            line=dict(color="#ef4444", width=2),
        )
    )
    fig.add_trace(
        go.Bar(
            x=history_df["step"],
            y=history_df["blocked_count"],
            name="Blocked Events",
            marker_color="rgba(245, 158, 11, 0.55)",
            yaxis="y2",
        )
    )

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#0b0f17",
        plot_bgcolor="#0b0f17",
        height=310,
        margin=dict(l=15, r=15, t=40, b=15),
        title=dict(text="P2P Traffic Activity & Blocked Events", font=dict(size=14)),
        xaxis=dict(title="Simulation Step", gridcolor="#1e293b"),
        yaxis=dict(title="Volume (KB)", gridcolor="#1e293b"),
        yaxis2=dict(title="Blocked Count", overlaying="y", side="right", showgrid=False),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1.0),
    )
    return fig


def build_classification_donut(summary: Dict[str, int]) -> go.Figure:
    """Donut chart of virtual node security classifications."""
    labels = ["Normal", "Suspicious", "High Risk", "Isolated"]
    values = [
        summary.get("normal_nodes", 0),
        summary.get("suspicious_nodes", 0),
        summary.get("high_risk_nodes", 0),
        summary.get("isolated_nodes", 0),
    ]
    colors = ["#10b981", "#f59e0b", "#ef4444", "#64748b"]

    fig = go.Figure(
        data=[
            go.Pie(
                labels=labels,
                values=values,
                hole=0.58,
                marker=dict(colors=colors, line=dict(color="#0b0f17", width=2)),
                textinfo="label+value",
            )
        ]
    )
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#0b0f17",
        plot_bgcolor="#0b0f17",
        height=310,
        margin=dict(l=10, r=10, t=40, b=10),
        title=dict(text="Node Security Distribution", font=dict(size=14)),
        showlegend=False,
    )
    return fig


def build_anomaly_score_chart(
    predictions_df: pd.DataFrame, suspicious_thresh: float, high_risk_thresh: float
) -> go.Figure:
    """Bar chart of per-node anomaly scores with threshold indicators."""
    fig = go.Figure()
    if predictions_df.empty:
        fig.update_layout(
            template="plotly_dark",
            paper_bgcolor="#0b0f17",
            plot_bgcolor="#0b0f17",
            height=300,
            title="AI Anomaly Scores (Run a Step to Populate)",
        )
        return fig

    sorted_df = predictions_df.sort_values("anomaly_score", ascending=False).head(30)
    color_map = {"NORMAL": "#10b981", "SUSPICIOUS": "#f59e0b", "HIGH_RISK": "#ef4444"}
    bar_colors = [color_map.get(c, "#38bdf8") for c in sorted_df["classification"]]

    fig.add_trace(
        go.Bar(
            x=sorted_df["node_id"],
            y=sorted_df["anomaly_score"],
            marker_color=bar_colors,
            name="Anomaly Score",
        )
    )
    fig.add_hline(
        y=suspicious_thresh,
        line_dash="dash",
        line_color="#f59e0b",
        annotation_text="Suspicious Threshold",
    )
    fig.add_hline(
        y=high_risk_thresh,
        line_dash="dash",
        line_color="#ef4444",
        annotation_text="High-Risk Threshold",
    )
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#0b0f17",
        plot_bgcolor="#0b0f17",
        height=320,
        margin=dict(l=15, r=15, t=40, b=20),
        title=dict(text="Top Node Anomaly Scores (Isolation Forest)", font=dict(size=14)),
        yaxis=dict(range=[0, 1.05], title="Normalized Anomaly Score", gridcolor="#1e293b"),
        xaxis=dict(title="Virtual Node ID", tickangle=-45),
    )
    return fig


def build_confusion_matrix_chart(cm: List[List[int]]) -> go.Figure:
    """Render a 2x2 confusion matrix heatmap for synthetic evaluation."""
    labels = ["Normal (0)", "Anomaly (1)"]
    fig = go.Figure(
        data=go.Heatmap(
            z=cm,
            x=[f"Pred {l}" for l in labels],
            y=[f"True {l}" for l in labels],
            colorscale="Blues",
            text=cm,
            texttemplate="%{text}",
            showscale=False,
        )
    )
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#0b0f17",
        plot_bgcolor="#0b0f17",
        height=270,
        margin=dict(l=20, r=20, t=40, b=20),
        title=dict(text="Synthetic Evaluation Confusion Matrix", font=dict(size=14)),
    )
    return fig
