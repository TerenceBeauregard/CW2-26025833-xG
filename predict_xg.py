"""Loads the xG pipeline and predicts the goal probability for raw StatsBomb shots."""
import joblib
import pandas as pd

from xg_features import RAW_COLUMNS

PENALTY_XG = 0.71  # conversion des penalties en match dans nos données (136 sur 192)
_pipeline = None


def load_pipeline(path):
    """Loads the pipeline once and keeps it in memory."""
    global _pipeline
    _pipeline = joblib.load(path)
    return _pipeline


def predict_xg(shots):
    """Returns the xG of each shot (a dict, a list of dicts, or a DataFrame)."""
    if _pipeline is None:
        raise RuntimeError("Appelle load_pipeline() avant predict_xg().")
    if isinstance(shots, dict):
        shots = [shots]
    shots = pd.DataFrame(shots)

    if "location" not in shots.columns or shots["location"].isna().any():
        raise ValueError("Each shot must contain 'location' [x, y].")
    for col in RAW_COLUMNS:
        if col not in shots.columns:
            shots[col] = None

    xg = _pipeline.predict_proba(shots[RAW_COLUMNS])[:, 1]
    is_penalty = (shots["shot_type"] == "Penalty").to_numpy()
    xg[is_penalty] = PENALTY_XG
    return xg.tolist()
