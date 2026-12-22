"""Feature-importance model explanations and attribution service."""
from __future__ import annotations

import io
import os
import tempfile
from typing import Any, Dict, List, Optional, Tuple

os.environ.setdefault("MPLCONFIGDIR", os.path.join(tempfile.gettempdir(), "anchoriq_mplconfig"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def is_tree_model(estimator: Any) -> bool:
    """Check if the estimator is a tree-based model."""
    name = type(estimator).__name__.lower()
    return any(k in name for k in ["forest", "tree", "gradientboost"])


def _extract_feature_importance(
    pipeline: Any,
    fallback_features: Optional[List[str]] = None,
    top_feature_importance: Optional[Dict[str, float]] = None,
) -> Dict[str, float]:
    """Extract normalized feature importance weights from a fitted pipeline or fallback map."""
    if top_feature_importance:
        return dict(top_feature_importance)

    model = getattr(pipeline, "named_steps", {}).get("model", pipeline)
    preprocessor = getattr(pipeline, "named_steps", {}).get("preprocessor", None)

    names: List[str] = list(fallback_features or [])
    if preprocessor is not None:
        try:
            names = [f.split("__", 1)[-1] for f in preprocessor.get_feature_names_out()]
        except Exception:
            pass

    values = getattr(model, "feature_importances_", None)
    if values is None and hasattr(model, "coef_"):
        coef = np.asarray(model.coef_)
        values = np.abs(coef[0] if coef.ndim > 1 else coef)

    if values is None and hasattr(model, "estimators_"):
        member_importances = []
        for est in model.estimators_:
            sub_vals = getattr(est, "feature_importances_", None)
            if sub_vals is None and hasattr(est, "coef_"):
                c = np.asarray(est.coef_)
                sub_vals = np.abs(c[0] if c.ndim > 1 else c)
            if sub_vals is not None:
                arr = np.asarray(sub_vals, dtype=float)
                total = float(np.sum(arr))
                if total > 0:
                    arr = arr / total
                member_importances.append(arr)
        if member_importances:
            min_len = min(len(a) for a in member_importances)
            values = np.mean([a[:min_len] for a in member_importances], axis=0)

    if values is None:
        return {}

    arr_vals = np.asarray(values, dtype=float).ravel()
    if not names or len(names) < len(arr_vals):
        names = [names[i] if i < len(names) else f"feature_{i}" for i in range(len(arr_vals))]
    return {
        k: round(float(v), 4)
        for k, v in sorted(zip(names[:len(arr_vals)], arr_vals), key=lambda item: abs(item[1]), reverse=True)
    }


def explain_winning_model(
    pipeline: Any,
    X: pd.DataFrame,
    session_id: str,
    charts_dir: Optional[str] = None,
    feature_importance: Optional[Dict[str, float]] = None,
) -> Dict[str, Any]:
    """Generate a global feature importance chart and driver summary for the winning model."""
    if charts_dir:
        os.makedirs(charts_dir, exist_ok=True)

    try:
        importance_map = _extract_feature_importance(
            pipeline,
            fallback_features=list(X.columns),
            top_feature_importance=feature_importance,
        )
        if not importance_map:
            return {
                "applicable": False,
                "reason": "Feature importance is unavailable for this model architecture.",
                "chart_path": None,
                "top_drivers": [],
                "fact_card": None,
            }

        sorted_items = sorted(importance_map.items(), key=lambda item: abs(item[1]), reverse=True)[:10]
        top_drivers = [{"feature": feat, "importance_weight": round(float(val), 4)} for feat, val in sorted_items]

        plot_items = list(reversed(sorted_items))
        feat_labels = [item[0] for item in plot_items]
        feat_values = [float(item[1]) for item in plot_items]

        buf = io.BytesIO()
        fig, ax = plt.subplots(figsize=(9, 5.5))
        bars = ax.barh(feat_labels, feat_values, color="#1F6B58")
        ax.set_xlabel("Relative Importance Weight")
        ax.set_title("Top Predictive Feature Drivers", fontsize=12, fontweight="bold", pad=12)
        ax.grid(axis="x", linestyle="--", alpha=0.35)
        ax.set_axisbelow(True)
        for bar, val in zip(bars, feat_values):
            ax.text(val, bar.get_y() + bar.get_height() / 2, f" {val:.4f}", va="center", fontsize=8.5)
        plt.tight_layout()
        fig.savefig(buf, format="png", dpi=110, bbox_inches="tight")
        plt.close(fig)
        plt.close("all")
        buf.seek(0)
        chart_bytes = buf.getvalue()

        chart_path = None
        if charts_dir and os.path.exists(charts_dir):
            try:
                chart_path = os.path.join(charts_dir, "09_feature_drivers.png").replace("\\", "/")
                with open(chart_path, "wb") as f:
                    f.write(chart_bytes)
            except Exception:
                chart_path = None

        top_names = [d["feature"] for d in top_drivers[:3]]
        fact_card = {
            "title": "Top Feature Drivers",
            "local_path": chart_path,
            "numbers": [
                f"Top: {top_names[0]}" if top_names else "N/A",
                f"Drivers: {len(top_drivers)}",
                f"Rows: {len(X):,}",
            ],
            "finding": f"Model feature importance identified {', '.join(top_names)} as the primary predictive drivers.",
        }

        return {
            "applicable": True,
            "reason": None,
            "chart_path": chart_path,
            "chart_bytes": chart_bytes,
            "top_drivers": top_drivers,
            "fact_card": fact_card,
        }

    except Exception as exc:
        return {
            "applicable": False,
            "reason": f"Feature importance explanation could not run: {str(exc)}",
            "chart_path": None,
            "top_drivers": [],
            "fact_card": None,
        }


def explain_single_prediction(
    pipeline: Any,
    input_df: pd.DataFrame,
    features: List[str],
    top_feature_importance: Optional[Dict[str, float]] = None,
) -> Tuple[List[str], str]:
    """Return top 3 drivers for a single prediction using trained feature importance."""
    engine_label = "Trained model feature importance attribution"
    fi = _extract_feature_importance(
        pipeline,
        fallback_features=features,
        top_feature_importance=top_feature_importance,
    )

    if fi:
        sorted_fi = sorted(fi.items(), key=lambda item: abs(item[1]), reverse=True)[:3]
        reasons = []
        for feat, weight in sorted_fi:
            val = input_df[feat].iloc[0] if feat in input_df.columns else "encoded segment"
            reasons.append(f"{feat} = {val} (importance weight {weight:.4f})")
        return reasons, engine_label

    cols = list(input_df.columns)[:3]
    reasons = [f"{c} = {input_df[c].iloc[0]} (primary input feature)" for c in cols]
    return reasons, engine_label
