"""Industrial system metrics for TIE pavement inspection evaluation.

Extends AAAI overlap metrics with miss rate (MR), false alarm rate (FAR),
ROC/PR operating points, and latency SLA summaries. Does not modify AAAI code.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np


@dataclass
class ConfusionCounts:
    tp: float = 0.0
    fp: float = 0.0
    fn: float = 0.0
    tn: float = 0.0

    def accumulate(self, other: "ConfusionCounts") -> "ConfusionCounts":
        return ConfusionCounts(
            tp=self.tp + other.tp,
            fp=self.fp + other.fp,
            fn=self.fn + other.fn,
            tn=self.tn + other.tn,
        )


def binary_confusion(
    pred: np.ndarray,
    target: np.ndarray,
    threshold: float = 0.5,
) -> ConfusionCounts:
    """Pixel-wise confusion for a single mask pair (H,W) or (1,H,W)."""
    p = np.asarray(pred).reshape(-1) >= float(threshold)
    t = np.asarray(target).reshape(-1) >= 0.5
    tp = float(np.logical_and(p, t).sum())
    fp = float(np.logical_and(p, ~t).sum())
    fn = float(np.logical_and(~p, t).sum())
    tn = float(np.logical_and(~p, ~t).sum())
    return ConfusionCounts(tp=tp, fp=fp, fn=fn, tn=tn)


def miss_rate(counts: ConfusionCounts, eps: float = 1e-8) -> float:
    """MR = FN / (TP + FN) — industrial leak / miss rate."""
    denom = counts.tp + counts.fn
    return float(counts.fn / (denom + eps))


def false_alarm_rate(counts: ConfusionCounts, eps: float = 1e-8) -> float:
    """FAR = FP / (FP + TN) — pixel-level false alarm rate."""
    denom = counts.fp + counts.tn
    return float(counts.fp / (denom + eps))


def precision_recall(counts: ConfusionCounts, eps: float = 1e-8) -> Tuple[float, float]:
    precision = float(counts.tp / (counts.tp + counts.fp + eps))
    recall = float(counts.tp / (counts.tp + counts.fn + eps))
    return precision, recall


def f1_score(counts: ConfusionCounts, eps: float = 1e-8) -> float:
    p, r = precision_recall(counts, eps=eps)
    return float(2.0 * p * r / (p + r + eps))


def industrial_summary(counts: ConfusionCounts) -> Dict[str, float]:
    precision, recall = precision_recall(counts)
    return {
        "tp": counts.tp,
        "fp": counts.fp,
        "fn": counts.fn,
        "tn": counts.tn,
        "miss_rate": miss_rate(counts),
        "false_alarm_rate": false_alarm_rate(counts),
        "precision": precision,
        "recall": recall,
        "f1": f1_score(counts),
    }


def sweep_thresholds(
    prob_maps: Sequence[np.ndarray],
    targets: Sequence[np.ndarray],
    thresholds: Optional[Sequence[float]] = None,
) -> List[Dict[str, float]]:
    """Build ROC/PR-style operating points over a threshold grid."""
    if thresholds is None:
        thresholds = [round(x, 3) for x in np.linspace(0.05, 0.95, 19)]
    rows: List[Dict[str, float]] = []
    for thr in thresholds:
        acc = ConfusionCounts()
        for prob, tgt in zip(prob_maps, targets):
            acc = acc.accumulate(binary_confusion(prob, tgt, threshold=float(thr)))
        row = industrial_summary(acc)
        row["threshold"] = float(thr)
        rows.append(row)
    return rows


def far_at_recall(
    curve: Sequence[Dict[str, float]],
    target_recall: float,
) -> Optional[Dict[str, float]]:
    """Smallest FAR among points with recall >= target_recall."""
    eligible = [r for r in curve if r.get("recall", 0.0) >= float(target_recall)]
    if not eligible:
        return None
    return min(eligible, key=lambda r: r["false_alarm_rate"])


def mr_at_far(
    curve: Sequence[Dict[str, float]],
    max_far: float,
) -> Optional[Dict[str, float]]:
    """Smallest MR among points with FAR <= max_far."""
    eligible = [r for r in curve if r.get("false_alarm_rate", 1.0) <= float(max_far)]
    if not eligible:
        return None
    return min(eligible, key=lambda r: r["miss_rate"])


@dataclass
class LatencySLA:
    samples_ms: List[float]

    def summary(self) -> Dict[str, float]:
        arr = np.asarray(self.samples_ms, dtype=np.float64)
        if arr.size == 0:
            return {
                "n": 0,
                "mean_ms": float("nan"),
                "p50_ms": float("nan"),
                "p95_ms": float("nan"),
                "fps_mean": float("nan"),
            }
        mean_ms = float(arr.mean())
        return {
            "n": int(arr.size),
            "mean_ms": mean_ms,
            "p50_ms": float(np.percentile(arr, 50)),
            "p95_ms": float(np.percentile(arr, 95)),
            "fps_mean": float(1000.0 / mean_ms) if mean_ms > 0 else 0.0,
        }


def meets_fps_sla(sla: Dict[str, float], min_fps: float = 60.0, use_p95: bool = True) -> bool:
    if use_p95:
        p95 = sla.get("p95_ms", float("inf"))
        return bool(p95 <= (1000.0 / float(min_fps)))
    return bool(sla.get("fps_mean", 0.0) >= float(min_fps))


def curve_to_jsonable(curve: Iterable[Dict[str, Any]]) -> List[Dict[str, Any]]:
    return [dict(row) for row in curve]


__all__ = [
    "ConfusionCounts",
    "LatencySLA",
    "binary_confusion",
    "curve_to_jsonable",
    "far_at_recall",
    "false_alarm_rate",
    "industrial_summary",
    "meets_fps_sla",
    "miss_rate",
    "mr_at_far",
    "precision_recall",
    "f1_score",
    "sweep_thresholds",
    "asdict",
]
