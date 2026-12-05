"""Module B: AI Threat Detection Engine using Scikit-learn Isolation Forest."""

from pathlib import Path
from typing import Any, Dict, Optional
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score
from sklearn.preprocessing import StandardScaler

from core.feature_extractor import FEATURE_COLUMNS


class AIThreatDetector:
    """Unsupervised anomaly detection for P2P behavioral telemetry."""

    def __init__(
        self,
        contamination: float = 0.15,
        n_estimators: int = 150,
        random_state: int = 42,
        suspicious_threshold: float = 0.52,
        high_risk_threshold: float = 0.72,
    ) -> None:
        if not 0.0 < contamination < 0.5:
            raise ValueError("contamination must be between 0.0 and 0.5.")
        if not 0.0 < suspicious_threshold < high_risk_threshold <= 1.0:
            raise ValueError("Thresholds must satisfy 0 < suspicious < high_risk <= 1.")

        self.contamination = contamination
        self.n_estimators = n_estimators
        self.random_state = random_state
        self.suspicious_threshold = suspicious_threshold
        self.high_risk_threshold = high_risk_threshold

        self.scaler = StandardScaler()
        self.model = IsolationForest(
            contamination=self.contamination,
            n_estimators=self.n_estimators,
            random_state=self.random_state,
        )
        self.is_trained: bool = False
        self._score_min: float = -0.3
        self._score_max: float = 0.3

    def _validate_features(self, df: pd.DataFrame) -> pd.DataFrame:
        missing = [col for col in FEATURE_COLUMNS if col not in df.columns]
        if missing:
            raise ValueError(f"Missing required feature columns: {missing}")
        if df.empty:
            raise ValueError("Feature DataFrame is empty.")
        return df[FEATURE_COLUMNS].astype(float)

    def train(self, df: pd.DataFrame) -> None:
        """Fit the scaler and Isolation Forest model on behavioral features."""
        X = self._validate_features(df)
        X_scaled = self.scaler.fit_transform(X)
        self.model.fit(X_scaled)
        raw_scores = self.model.decision_function(X_scaled)
        self._score_min = float(np.min(raw_scores))
        self._score_max = float(np.max(raw_scores))
        self.is_trained = True

    def _normalize_anomaly_score(self, raw_scores: np.ndarray) -> np.ndarray:
        """Convert IsolationForest decision_function (higher=normal) to [0, 1] risk score."""
        span = max(1e-6, self._score_max - self._score_min)
        normalized_normality = (raw_scores - self._score_min) / span
        risk_scores = 1.0 - np.clip(normalized_normality, 0.0, 1.0)
        return np.round(risk_scores, 4)

    def predict(self, features_df: pd.DataFrame) -> pd.DataFrame:
        """Score node features and classify into NORMAL, SUSPICIOUS, or HIGH_RISK."""
        if not self.is_trained:
            raise RuntimeError("AIThreatDetector must be trained or loaded before calling predict.")

        X = self._validate_features(features_df)
        X_scaled = self.scaler.transform(X)
        raw_scores = self.model.decision_function(X_scaled)
        anomaly_scores = self._normalize_anomaly_score(raw_scores)

        classifications = []
        confidences = []
        is_anomaly = []

        for score in anomaly_scores:
            if score >= self.high_risk_threshold:
                classifications.append("HIGH_RISK")
                conf = 0.75 + 0.25 * min(1.0, (score - self.high_risk_threshold) / max(1e-6, 1.0 - self.high_risk_threshold))
                is_anomaly.append(1)
            elif score >= self.suspicious_threshold:
                classifications.append("SUSPICIOUS")
                conf = 0.55 + 0.20 * ((score - self.suspicious_threshold) / max(1e-6, self.high_risk_threshold - self.suspicious_threshold))
                is_anomaly.append(1)
            else:
                classifications.append("NORMAL")
                conf = 0.65 + 0.35 * (1.0 - score / max(1e-6, self.suspicious_threshold))
                is_anomaly.append(0)
            confidences.append(round(float(np.clip(conf, 0.0, 1.0)), 4))

        result = pd.DataFrame(
            {
                "anomaly_score": anomaly_scores,
                "classification": classifications,
                "confidence": confidences,
                "is_anomaly": is_anomaly,
            }
        )
        if "node_id" in features_df.columns:
            result.insert(0, "node_id", features_df["node_id"].values)
        return result

    def evaluate(self, labeled_df: pd.DataFrame) -> Dict[str, Any]:
        """Evaluate anomaly detection performance on labeled synthetic data."""
        if "is_anomaly" not in labeled_df.columns:
            raise ValueError("labeled_df must include an 'is_anomaly' binary ground-truth column.")
        preds = self.predict(labeled_df)
        y_true = labeled_df["is_anomaly"].astype(int).values
        y_pred = preds["is_anomaly"].astype(int).values

        cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
        return {
            "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
            "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
            "f1_score": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
            "confusion_matrix": cm.tolist(),
            "support_normal": int(np.sum(y_true == 0)),
            "support_anomaly": int(np.sum(y_true == 1)),
        }

    def save(self, model_path: Path, scaler_path: Path) -> None:
        """Persist trained model, scaler, and score bounds with joblib."""
        if not self.is_trained:
            raise RuntimeError("Cannot save an untrained detector.")
        m_path = Path(model_path)
        s_path = Path(scaler_path)
        m_path.parent.mkdir(parents=True, exist_ok=True)
        s_path.parent.mkdir(parents=True, exist_ok=True)

        joblib.dump(
            {
                "model": self.model,
                "score_min": self._score_min,
                "score_max": self._score_max,
                "suspicious_threshold": self.suspicious_threshold,
                "high_risk_threshold": self.high_risk_threshold,
            },
            m_path,
        )
        joblib.dump(self.scaler, s_path)

    def load(self, model_path: Path, scaler_path: Path) -> None:
        """Load a previously saved model and scaler."""
        m_path = Path(model_path)
        s_path = Path(scaler_path)
        if not m_path.exists() or not s_path.exists():
            raise FileNotFoundError("Model or scaler file not found.")
        bundle = joblib.load(m_path)
        self.model = bundle["model"]
        self._score_min = float(bundle["score_min"])
        self._score_max = float(bundle["score_max"])
        self.suspicious_threshold = float(bundle.get("suspicious_threshold", self.suspicious_threshold))
        self.high_risk_threshold = float(bundle.get("high_risk_threshold", self.high_risk_threshold))
        self.scaler = joblib.load(s_path)
        self.is_trained = True
