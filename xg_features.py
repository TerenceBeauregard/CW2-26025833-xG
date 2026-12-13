"""Calcul des variables d'un modèle xG à partir de tirs StatsBomb bruts."""
import numpy as np
import pandas as pd

GOAL_X = 120
GOAL_Y = 40
POST_LEFT_Y = 36
POST_RIGHT_Y = 44

NUMERIC_FEATURES = ["distance", "log_distance", "angle", "defenders_in_cone",
                    "nearest_defender", "keeper_distance"]
CATEGORICAL_FEATURES = ["shot_type", "shot_body_part", "shot_technique", "play_pattern"]
FLAG_COLUMNS = ["under_pressure", "shot_first_time", "shot_one_on_one",
                "shot_aerial_won", "shot_open_goal", "shot_follows_dribble"]
BOOLEAN_FEATURES = [*FLAG_COLUMNS, "assisted"]
RAW_COLUMNS = ["location", "shot_freeze_frame", "shot_key_pass_id",
               *CATEGORICAL_FEATURES, *FLAG_COLUMNS]


def shot_geometry(location):
    """Distance (yards) and angle (degrees) between the shooter and the goal."""
    x, y = location
    distance = np.hypot(GOAL_X - x, GOAL_Y - y)
    angle_left = np.arctan2(POST_LEFT_Y - y, GOAL_X - x)
    angle_right = np.arctan2(POST_RIGHT_Y - y, GOAL_X - x)
    return distance, np.degrees(abs(angle_right - angle_left))


def in_triangle(point, a, b, c):
    """True if the point is in the triangle formed by a, b and c."""
    def cross(p1, p2, p3):
        return (p1[0] - p3[0]) * (p2[1] - p3[1]) - (p2[0] - p3[0]) * (p1[1] - p3[1])
    d1, d2, d3 = cross(point, a, b), cross(point, b, c), cross(point, c, a)
    has_neg = (d1 < 0) or (d2 < 0) or (d3 < 0)
    has_pos = (d1 > 0) or (d2 > 0) or (d3 > 0)
    return not (has_neg and has_pos)


def freeze_frame_features(location, freeze_frame):
    """Defenders in the cone, closest defender, goalkeeper distance."""
    if not isinstance(freeze_frame, list):
        return np.nan, np.nan, np.nan
    post_left, post_right = (GOAL_X, POST_LEFT_Y), (GOAL_X, POST_RIGHT_Y)
    opponents = [p for p in freeze_frame if not p["teammate"]]
    keeper = [p for p in opponents if p["position"]["name"] == "Goalkeeper"]
    defenders = [p for p in opponents if p["position"]["name"] != "Goalkeeper"]

    in_cone = sum(in_triangle(p["location"], location, post_left, post_right) for p in defenders)
    nearest = (min(np.hypot(p["location"][0] - location[0], p["location"][1] - location[1])
                   for p in defenders) if defenders else np.nan)
    if keeper:
        kx, ky = keeper[0]["location"]
        keeper_distance = np.hypot(GOAL_X - kx, GOAL_Y - ky)
    else:
        keeper_distance = np.nan
    return in_cone, nearest, keeper_distance


def build_features(shots):
    """Transforms raw shots into an array of variables for the model."""
    out = pd.DataFrame(index=shots.index)

    geometry = shots["location"].apply(shot_geometry)
    out["distance"] = geometry.str[0]
    out["log_distance"] = np.log1p(out["distance"])
    out["angle"] = geometry.str[1]

    ff = [freeze_frame_features(loc, frame)
          for loc, frame in zip(shots["location"], shots["shot_freeze_frame"])]
    out["defenders_in_cone"] = [f[0] for f in ff]
    out["nearest_defender"] = [f[1] for f in ff]
    out["keeper_distance"] = [f[2] for f in ff]

    for col in CATEGORICAL_FEATURES:
        out[col] = shots[col].astype(str)
    for col in FLAG_COLUMNS:
        out[col] = shots[col].eq(True).astype(int)
    out["assisted"] = shots["shot_key_pass_id"].notna().astype(int)
    return out
