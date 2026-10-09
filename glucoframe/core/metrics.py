import numpy as np
from simglucose.analysis.risk import risk_index


def glucose_metrics(bg):
    """Klinikai metrikák egy BG-sorozatból (mg/dL)."""
    bg = np.asarray(bg, dtype=float)
    lbgi, hbgi, ri = risk_index(bg, len(bg))
    return {
        "TIR": float(np.mean((bg >= 70) & (bg <= 180)) * 100),
        "TBR70": float(np.mean(bg < 70) * 100),
        "TBR54": float(np.mean(bg < 54) * 100),
        "TAR180": float(np.mean(bg > 180) * 100),
        "TAR250": float(np.mean(bg > 250) * 100),
        "mean_bg": float(bg.mean()),
        "CV": float(bg.std() / bg.mean() * 100),
        "LBGI": float(lbgi),
        "HBGI": float(hbgi),
        "RI": float(ri),
    }
