"""Out-of-sample probability calibration and threshold monotonicity enforcement."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.isotonic import IsotonicRegression

HORIZON_BINS: tuple[tuple[str, float, float], ...] = (
    ("1_6h", 0.0, 6.0),
    ("7_12h", 6.0, 12.0),
    ("13_24h", 12.0, 24.0),
    ("25_43h", 24.0, 43.0),
)


@dataclass
class HorizonCalibrator:
    """Fits separate isotonic calibrators per forecast horizon bucket."""

    calibrators: dict[str, IsotonicRegression]
    fallback: IsotonicRegression

    @classmethod
    def fit(cls, raw_probs: np.ndarray, y_true: np.ndarray, horizon_h: np.ndarray) -> "HorizonCalibrator":
        fallback = IsotonicRegression(y_min=1e-4, y_max=1.0 - 1e-4, out_of_bounds="clip")
        fallback.fit(raw_probs, y_true)
        cals: dict[str, IsotonicRegression] = {}
        for name, lo, hi in HORIZON_BINS:
            mask = (horizon_h > lo) & (horizon_h <= hi)
            if mask.sum() >= 200 and len(np.unique(y_true[mask])) == 2:
                ir = IsotonicRegression(y_min=1e-4, y_max=1.0 - 1e-4, out_of_bounds="clip")
                ir.fit(raw_probs[mask], y_true[mask])
                cals[name] = ir
        return cls(calibrators=cals, fallback=fallback)

    def predict(self, raw_probs: np.ndarray, horizon_h: np.ndarray) -> np.ndarray:
        out = self.fallback.predict(raw_probs).astype(np.float32)
        for name, lo, hi in HORIZON_BINS:
            ir = self.calibrators.get(name)
            if ir is None:
                continue
            mask = (horizon_h > lo) & (horizon_h <= hi)
            if mask.any():
                out[mask] = ir.predict(raw_probs[mask])
        return np.clip(out, 1e-4, 1.0 - 1e-4)


def enforce_category_monotonicity(
    p_cat_low: np.ndarray,
    p_lifr: np.ndarray,
    p_ifr_or_worse: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Ensure P(CAT-LOW) <= P(LIFR) <= P(IFR_OR_WORSE) at every forecast point."""
    low = np.clip(p_cat_low, 0.0, 1.0)
    lifr = np.maximum(low, np.clip(p_lifr, 0.0, 1.0))
    ifr = np.maximum(lifr, np.clip(p_ifr_or_worse, 0.0, 1.0))
    return low, lifr, ifr
