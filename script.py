"""SUB-0015C: row-independent SUB-0011C chain (FEATURE-R17, two seeds averaged) + FEATURE-R22 pitcher-platoon correction.

Each test row is predicted from (a) its own official inputs, (b) the immutable
official-train R17 state (per pitcher/batter cumulative counts at season end),
(c) sixteen frozen CatBoost models (eight seeds), (d) frozen per-seed hand-half and count-hand dictionaries,
(e) the immutable official-train R22 platoon state (per pitcher x batter-hand cumulative counts at season end) and a frozen beta.
No other test row influences a prediction: no groupby/rolling/rank/frequency/state update on test.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier


ID_COL = "row_id"
TARGET_COL = "control_success"
ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
MODEL_DIR = ROOT / "model"
OUTPUT_DIR = ROOT / "output"

# ---- FEATURE-R17 row-local transform (generated from src/feature_r17_asof_season_decomp.py) ----
PITCHER_RATES = [('asof_pitcher_success_rate', 'success'), ('asof_pitcher_middle_rate', 'middle'), ('asof_pitcher_reverse_rate', 'reverse'), ('asof_pitcher_ball_rate', 'ball'), ('asof_pitcher_strike_rate', 'strike')]

PITCHMIX_RATES = [('asof_pitcher_fastball_rate', 'fastball'), ('asof_pitcher_breaking_rate', 'breaking'), ('asof_pitcher_offspeed_rate', 'offspeed')]

BATTER_RATES = [('asof_batter_success_rate', 'success'), ('asof_batter_middle_rate', 'middle')]

FEATURES = ['r17_ts_pitcher_n', 'r17_ts_pitcher_success_rate', 'r17_ts_pitcher_middle_rate', 'r17_ts_pitcher_reverse_rate', 'r17_ts_pitcher_ball_rate', 'r17_ts_pitcher_strike_rate', 'r17_ts_pitcher_fastball_rate', 'r17_ts_pitcher_breaking_rate', 'r17_ts_pitcher_offspeed_rate', 'r17_prev_pitcher_n', 'r17_prev_pitcher_success_rate', 'r17_ts_batter_n', 'r17_ts_batter_success_rate', 'r17_ts_batter_middle_rate', 'r17_prev_batter_n', 'r17_prev_batter_success_rate']

STATE_COLUMNS_PITCHER = ['n', 'success', 'middle', 'reverse', 'ball', 'strike', 'mix_n', 'fastball', 'breaking', 'offspeed']

STATE_COLUMNS_BATTER = ['n', 'success', 'middle']

def _lookup(frame: pd.DataFrame, state: pd.DataFrame, entity: str, columns: list[str], prefix: str) -> pd.DataFrame:
    key = pd.DataFrame({
        entity: frame[entity].to_numpy(),
        "state_season": frame["season"].to_numpy(np.int64) - 1,
    })
    max_state = int(state["state_season"].max())
    key["state_season"] = key["state_season"].clip(upper=max_state)
    merged = key.merge(state, on=[entity, "state_season"], how="left", sort=False)
    if len(merged) != len(frame):
        raise AssertionError("state lookup changed row count")
    out = pd.DataFrame(index=frame.index)
    for column in columns:
        out[f"{prefix}{column}"] = merged[column].fillna(0).to_numpy(np.int64)
    return out


def _season_rate(cum_now: np.ndarray, cum_prev: np.ndarray, ts_n: np.ndarray) -> np.ndarray:
    valid = ts_n > 0
    count = cum_now - cum_prev
    value = np.where(valid, count / np.where(valid, ts_n, 1), np.nan)
    return np.clip(value, 0.0, 1.0)


def add_features(frame: pd.DataFrame, states: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Return ``frame`` plus the 16 R17 features.  Row-local given ``states``."""
    out = frame.copy()
    sp = _lookup(frame, states["pitcher"], "pitcher_id", STATE_COLUMNS_PITCHER, "sp_")
    sb = _lookup(frame, states["batter"], "batter_id", STATE_COLUMNS_BATTER, "sb_")

    n = frame["asof_pitcher_n"].to_numpy(np.int64)
    ts_n = n - sp["sp_n"].to_numpy(np.int64)
    out["r17_ts_pitcher_n"] = np.clip(ts_n, 0, None).astype(np.float64)
    for column, short in PITCHER_RATES:
        rate = pd.to_numeric(frame[column], errors="coerce").fillna(0.0).to_numpy(np.float64)
        out[f"r17_ts_pitcher_{short}_rate"] = _season_rate(np.round(rate * n), sp[f"sp_{short}"].to_numpy(np.float64), ts_n)
    mix_n = frame["asof_pitcher_pitchmix_n"].to_numpy(np.int64)
    ts_mix = mix_n - sp["sp_mix_n"].to_numpy(np.int64)
    for column, short in PITCHMIX_RATES:
        rate = pd.to_numeric(frame[column], errors="coerce").fillna(0.0).to_numpy(np.float64)
        out[f"r17_ts_pitcher_{short}_rate"] = _season_rate(np.round(rate * mix_n), sp[f"sp_{short}"].to_numpy(np.float64), ts_mix)
    prev_n = sp["sp_n"].to_numpy(np.float64)
    out["r17_prev_pitcher_n"] = prev_n
    out["r17_prev_pitcher_success_rate"] = np.where(prev_n > 0, sp["sp_success"].to_numpy(np.float64) / np.where(prev_n > 0, prev_n, 1), np.nan)

    bn = frame["asof_batter_n"].to_numpy(np.int64)
    ts_bn = bn - sb["sb_n"].to_numpy(np.int64)
    out["r17_ts_batter_n"] = np.clip(ts_bn, 0, None).astype(np.float64)
    for column, short in BATTER_RATES:
        rate = pd.to_numeric(frame[column], errors="coerce").fillna(0.0).to_numpy(np.float64)
        out[f"r17_ts_batter_{short}_rate"] = _season_rate(np.round(rate * bn), sb[f"sb_{short}"].to_numpy(np.float64), ts_bn)
    prev_bn = sb["sb_n"].to_numpy(np.float64)
    out["r17_prev_batter_n"] = prev_bn
    out["r17_prev_batter_success_rate"] = np.where(prev_bn > 0, sb["sb_success"].to_numpy(np.float64) / np.where(prev_bn > 0, prev_bn, 1), np.nan)
    return out

# ---- FEATURE-R22 row-local transform (generated from src/feature_r22_pitcher_platoon.py; state lookup only) ----
R22_STATE_COLUMNS = ["n_h1", "s_h1", "e_h1", "n_h2", "s_h2", "e_h2"]


def r22_platoon_dev(frame: pd.DataFrame, state: pd.DataFrame, horizon: int, alpha: float) -> np.ndarray:
    key = pd.DataFrame({"pitcher_id": frame["pitcher_id"].to_numpy(),
                        "state_season": np.minimum(frame["season"].to_numpy(np.int64) - 1, horizon)})
    merged = key.merge(state, on=["pitcher_id", "state_season"], how="left", sort=False)
    if len(merged) != len(frame):
        raise ValueError("R22 state lookup changed row count")
    bh = frame["batter_hand"].to_numpy(np.int64)
    vals = {c: merged[c].fillna(0.0).to_numpy(np.float64) for c in R22_STATE_COLUMNS}
    is1 = bh == 1
    n_b = np.where(is1, vals["n_h1"], vals["n_h2"]); s_b = np.where(is1, vals["s_h1"], vals["s_h2"]); e_b = np.where(is1, vals["e_h1"], vals["e_h2"])
    n_o = np.where(is1, vals["n_h2"], vals["n_h1"]); s_o = np.where(is1, vals["s_h2"], vals["s_h1"]); e_o = np.where(is1, vals["e_h2"], vals["e_h1"])
    n_all = n_b + n_o
    both = (n_b > 0) & (n_o > 0)
    z_b = np.where(n_b > 0, (s_b - e_b) / np.where(n_b > 0, n_b, 1.0), 0.0)
    z_all = np.where(n_all > 0, (s_b + s_o - e_b - e_o) / np.where(n_all > 0, n_all, 1.0), 0.0)
    dev = np.where(both, z_b - z_all, 0.0)
    n_eff = np.where(both, n_b * n_o / np.where(n_all > 0, n_all, 1.0), 0.0)
    return dev * n_eff / (n_eff + alpha)


def require_ids(frame: pd.DataFrame, name: str) -> None:
    if ID_COL not in frame or frame[ID_COL].isna().any() or not frame[ID_COL].is_unique:
        raise ValueError(f"{name}.{ID_COL} must be present, non-null, and unique")


def add_context_features(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    count = out["balls_before"].astype(str) + "-" + out["strikes_before"].astype(str)
    hand = out["pitcher_hand"].astype(str) + "_" + out["batter_hand"].astype(str)
    score_state = np.select(
        [out["score_diff_pitcher_team"] < 0, out["score_diff_pitcher_team"] > 0],
        ["trail", "lead"], default="tie",
    )
    out["r4_count_state"] = count
    out["r4_count_x_hand"] = count + "|" + hand
    out["r4_count_x_base"] = count + "|" + out["base_state"].astype(str)
    out["r4_full_count"] = (out["balls_before"].eq(3) & out["strikes_before"].eq(2)).astype("int8")
    out["r4_li_x_score_diff"] = out["li"] * out["score_diff_pitcher_team"]
    out["r4_li_x_abs_score_diff"] = out["li"] * out["score_diff_pitcher_team"].abs()
    out["r4_li_x_score_state"] = out["li"].astype(str) + "|" + pd.Series(score_state, index=out.index).astype(str)
    out["r4_late_x_close"] = (out["inning"].ge(7) & out["score_diff_pitcher_team"].abs().le(1)).astype("int8")
    return out


def encode_categories(frame: pd.DataFrame, categorical_columns: list, levels: dict) -> pd.DataFrame:
    encoded = frame.copy()
    for column in categorical_columns:
        mapping = {value: index for index, value in enumerate(levels[column])}
        values = encoded[column].fillna("__MISSING__").astype(str)
        encoded[column] = values.map(mapping).fillna(-1).astype("int32")
    return encoded


def load_states(config: dict) -> dict:
    pitcher = pd.read_csv(MODEL_DIR / config["r17_state_pitcher"])
    batter = pd.read_csv(MODEL_DIR / config["r17_state_batter"])
    platoon = pd.read_csv(MODEL_DIR / config["r22_state_pitcher"])
    platoon["pitcher_id"] = platoon["pitcher_id"].astype("int64")
    platoon["state_season"] = platoon["state_season"].astype("int64")
    for column in R22_STATE_COLUMNS:
        platoon[column] = platoon[column].astype("float64")
    if platoon.duplicated(["pitcher_id", "state_season"]).any():
        raise ValueError("R22 state keys must be unique")
    for column in ["pitcher_id", "state_season", *STATE_COLUMNS_PITCHER]:
        pitcher[column] = pitcher[column].astype("int64")
    for column in ["batter_id", "state_season", *STATE_COLUMNS_BATTER]:
        batter[column] = batter[column].astype("int64")
    if pitcher.duplicated(["pitcher_id", "state_season"]).any() or batter.duplicated(["batter_id", "state_season"]).any():
        raise ValueError("R17 state keys must be unique")
    return {"pitcher": pitcher, "batter": batter, "platoon": platoon}




# ============================================================
# TOP2 frozen train-only residual correction
# ============================================================

def apply_top2_correction(rows, prediction, config):

    top2_cfg = config.get("top2", {})

    if not top2_cfg.get("enabled", False):
        return np.asarray(
            prediction,
            dtype=np.float64
        )

    # frozen train-only state
    top2_hand = pd.read_csv(
        MODEL_DIR
        / top2_cfg["hand"]["state_file"]
    )

    top2_pitcher = pd.read_csv(
        MODEL_DIR
        / top2_cfg["pitcher"]["state_file"]
    )


    # --------------------------------------------------------
    # A. hand_count_outs
    # --------------------------------------------------------

    hand_cols = (
        top2_cfg["hand"]["group_cols"]
    )

    hand_state = (
        top2_hand[
            hand_cols + ["correction"]
        ]
    )

    hand_lookup = (
        rows[hand_cols]
        .reset_index()
        .merge(
            hand_state,
            on=hand_cols,
            how="left",
        )
        .set_index("index")
        .reindex(rows.index)
    )

    hand_corr = (
        hand_lookup["correction"]
        .fillna(
            float(
                top2_cfg["hand"]["fallback"]
            )
        )
        .to_numpy(dtype=np.float64)
    )

    hand_corr = np.clip(
        hand_corr,
        -float(
            top2_cfg["hand"]["clip"]
        ),
        float(
            top2_cfg["hand"]["clip"]
        ),
    )


    # --------------------------------------------------------
    # B. pitcher_count
    # --------------------------------------------------------

    pitcher_cols = (
        top2_cfg["pitcher"]["group_cols"]
    )

    pitcher_state = (
        top2_pitcher[
            pitcher_cols + ["correction"]
        ]
    )

    pitcher_lookup = (
        rows[pitcher_cols]
        .reset_index()
        .merge(
            pitcher_state,
            on=pitcher_cols,
            how="left",
        )
        .set_index("index")
        .reindex(rows.index)
    )

    pitcher_corr = (
        pitcher_lookup["correction"]
        .fillna(
            float(
                top2_cfg["pitcher"]["fallback"]
            )
        )
        .to_numpy(dtype=np.float64)
    )

    pitcher_corr = np.clip(
        pitcher_corr,
        -float(
            top2_cfg["pitcher"]["clip"]
        ),
        float(
            top2_cfg["pitcher"]["clip"]
        ),
    )


    # --------------------------------------------------------
    # C. 50 : 50 blend
    # --------------------------------------------------------

    final_corr = (
        float(
            top2_cfg["blend_hand"]
        )
        * hand_corr

        +

        float(
            top2_cfg["blend_pitcher"]
        )
        * pitcher_corr
    )

    return np.clip(
        np.asarray(
            prediction,
            dtype=np.float64
        )
        + final_corr,
        0.0,
        1.0,
    )





def apply_hands_base_correction(rows: pd.DataFrame, prediction: np.ndarray, config: dict) -> np.ndarray:
    """
    Frozen pitcher_hand x batter_hand x base_state residual correction.
    Uses only a frozen official-train state table.
    """

    cfg = config.get("hands_base", {})

    if not cfg.get("enabled", False):
        return prediction

    state_path = MODEL_DIR / cfg.get(
        "state_file",
        "hands_base_state.csv"
    )

    state = pd.read_csv(state_path)

    required = {
        "hands_base_key",
        "correction",
    }

    missing = required - set(state.columns)

    if missing:
        raise ValueError(
            f"hands_base state missing columns: {sorted(missing)}"
        )

    if state["hands_base_key"].duplicated().any():
        raise ValueError(
            "duplicate hands_base_key"
        )

    key = (
        rows["pitcher_hand"]
        .fillna("__NA__")
        .astype(str)
        + "|"
        + rows["batter_hand"]
        .fillna("__NA__")
        .astype(str)
        + "|"
        + rows["base_state"]
        .fillna("__NA__")
        .astype(str)
    )

    corr_map = dict(
        zip(
            state["hands_base_key"].astype(str),
            pd.to_numeric(
                state["correction"],
                errors="raise"
            )
        )
    )

    fallback = float(
        cfg.get(
            "fallback",
            0.0
        )
    )

    corr = (
        key.map(corr_map)
        .fillna(fallback)
        .to_numpy(dtype=np.float64)
    )

    clip = float(
        cfg.get(
            "clip",
            0.010
        )
    )

    strength = float(
        cfg.get(
            "strength",
            0.75
        )
    )

    corr = np.clip(
        corr,
        -clip,
        clip
    )

    return np.clip(
        np.asarray(
            prediction,
            dtype=np.float64
        )
        + strength * corr,
        0.0,
        1.0
    )


def predict_rows(rows: pd.DataFrame, config: dict, levels: dict, states: dict) -> np.ndarray:
    base = rows.loc[:, config["raw_features"]].copy()
    for column in ["season", "pitcher_id", "batter_id", "asof_pitcher_n", "asof_pitcher_pitchmix_n", "asof_batter_n"]:
        base[column] = pd.to_numeric(base[column], errors="raise").astype("int64")
    featured = add_features(base, states)                       # row-local: own inputs + frozen state only
    context_frame = add_context_features(featured.loc[:, config["raw_features"] + config["r17_features"]])
    hand_key = rows["pitcher_hand"].astype(str) + "_" + rows["batter_hand"].astype(str)
    count_key = rows["balls_before"].astype(str) + "-" + rows["strikes_before"].astype(str) + "|" + hand_key
    total = np.zeros(len(rows), dtype=np.float64)
    for member in config["members"]:
        raw_encoded = encode_categories(featured.loc[:, config["raw_model_features"]], config["raw_cats"], levels[member["raw_levels"]])
        context_encoded = encode_categories(context_frame, config["context_cats"], levels[member["context_levels"]])
        raw_model = CatBoostClassifier(); raw_model.load_model(str(MODEL_DIR / member["raw_model"]))
        context_model = CatBoostClassifier(); context_model.load_model(str(MODEL_DIR / member["context_model"]))
        raw_prediction = raw_model.predict_proba(raw_encoded.loc[:, config["raw_model_features"]])[:, 1]
        context_prediction = context_model.predict_proba(context_encoded.loc[:, config["context_model_features"]])[:, 1]
        blended = float(config["blend_raw"]) * raw_prediction + float(config["blend_context"]) * context_prediction
        row_shift = hand_key.map(member["calibration_hand_shifts"]).fillna(float(member["calibration_fallback_shift"])).to_numpy(dtype=np.float64)
        parent_prediction = np.clip(blended + row_shift, 0.0, 1.0)
        base_correction = count_key.map(member["count_hand_mapping"]).fillna(0.0).to_numpy(dtype=np.float64)
        base_correction -= hand_key.map(member["count_hand_hand_center"]).fillna(0.0).to_numpy(dtype=np.float64)
        base_correction = np.clip(base_correction, -float(member["count_hand_base_clip"]), float(member["count_hand_base_clip"]))
        member_prediction = np.clip(parent_prediction + float(member["count_hand_shrink"]) * base_correction, 0.0, 1.0)
        total = total + float(config["member_weight"]) * member_prediction
    averaged = np.clip(total, 0.0, 1.0)
    dev = r22_platoon_dev(base, states["platoon"], int(config["r22_state_through_season"]), float(config["r22_alpha"]))
    correction = np.clip(float(config["r22_beta"]) * dev, -float(config["r22_clip"]), float(config["r22_clip"]))
    drift = np.where(rows["game_type"].astype(str).to_numpy() == "R", float(config.get("drift_shift_R", 0.0)), 0.0)  # row-local
    prediction = np.clip(averaged + correction + drift, 0.0, 1.0)

    # ---- TOP2 frozen residual correction ----
    prediction = apply_top2_correction(
        rows,
        prediction,
        config,
    )

    # ---- HANDS x BASE frozen residual correction ----
    prediction = apply_hands_base_correction(
        rows,
        prediction,
        config,
    )

    if not np.isfinite(prediction).all():
        raise ValueError("Predictions contain NaN or infinity")
    return prediction


def main() -> None:
    started = time.time()
    config = json.loads((MODEL_DIR / "config.json").read_text(encoding="utf-8"))
    levels = {}
    for member in config["members"]:
        for key in ("raw_levels", "context_levels"):
            levels[member[key]] = json.loads((MODEL_DIR / member[key]).read_text(encoding="utf-8"))
    states = load_states(config)
    test = pd.read_csv(DATA_DIR / "test.csv", encoding="utf-8-sig", low_memory=False)
    sample = pd.read_csv(DATA_DIR / "sample_submission.csv", encoding="utf-8-sig")
    require_ids(test, "test")
    require_ids(sample, "sample_submission")
    if list(sample.columns) != [ID_COL, TARGET_COL]:
        raise ValueError(f"Unexpected sample schema: {list(sample.columns)}")
    expected = {ID_COL, *config["raw_features"]}
    if set(test.columns) != expected:
        raise ValueError(f"test schema mismatch; missing={sorted(expected-set(test.columns))}, extra={sorted(set(test.columns)-expected)}")
    if len(test) != len(sample) or set(test[ID_COL]) != set(sample[ID_COL]):
        raise ValueError("test and sample_submission IDs do not match")

    prediction = predict_rows(test, config, levels, states)
    by_id = pd.Series(prediction, index=test[ID_COL].to_numpy())
    ordered = by_id.reindex(sample[ID_COL].to_numpy())
    if ordered.isna().any():
        raise ValueError("Prediction coverage is incomplete")
    output = sample[[ID_COL]].copy()
    output[TARGET_COL] = ordered.to_numpy(dtype=np.float64)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    output_path = OUTPUT_DIR / "submission.csv"
    output.to_csv(output_path, index=False, encoding="utf-8")
    print(f"Saved {output_path} rows={len(output):,} seconds={time.time()-started:.2f}")


if __name__ == "__main__":
    main()
