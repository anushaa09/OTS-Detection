"""
data_generator.py
Generates synthetic longitudinal training data for army recruits.
Each recruit has 56 days (8 weeks) of daily records.

Columns produced:
    recruit_id, day, week, session_duration_min, session_rpe,
    training_load, resting_hr, sleep_hours, wellness_score,
    run_time_min, strength_score, ots_label
"""

import numpy as np
import pandas as pd
import os

np.random.seed(42)

N_RECRUITS   = 200
N_DAYS       = 56          # 8 weeks
OVERTRAIN_FRAC = 0.30      # 30 % recruits develop OTS


def _generate_recruit(recruit_id: int, overtrain: bool) -> pd.DataFrame:
    rows = []

    # ── Individual baselines ──────────────────────────────────────────────────
    base_load     = np.random.normal(450, 60)          # AU per session
    base_rhr      = np.random.normal(62, 5)            # bpm
    base_sleep    = np.random.normal(7.2, 0.5)         # hours
    base_wellness = np.random.normal(8.0, 0.6)         # 1–10
    base_run      = np.random.normal(13.0, 1.0)        # minutes for 2.4 km
    base_strength = np.random.normal(70, 8)            # composite score

    for day in range(1, N_DAYS + 1):
        week = (day - 1) // 7 + 1

        # ── Progressive overload (normal periodisation) ───────────────────────
        load_factor = 1.0 + 0.03 * week       # +3 % per week baseline

        if overtrain:
            # Abrupt load spike from week 4 onwards
            if week >= 4:
                load_factor += 0.06 * (week - 3)      # extra ramp
            # Random "mega session" every ~10 days
            if day % 10 == 0:
                load_factor += np.random.uniform(0.15, 0.30)

        duration = np.clip(np.random.normal(60 * load_factor, 8), 30, 120)
        rpe      = np.clip(np.random.normal(6.5 * load_factor, 0.8), 1, 10)
        t_load   = duration * rpe                      # Session RPE × duration

        # ── Physiological responses ───────────────────────────────────────────
        if overtrain and week >= 5:
            decay        = (week - 4) * 0.04
            rhr_noise    = np.random.normal(base_rhr  * (1 + decay), 3)
            sleep_noise  = np.random.normal(base_sleep * (1 - decay * 0.5), 0.4)
            wellness_noise = np.random.normal(base_wellness * (1 - decay * 0.6), 0.5)
            run_noise    = np.random.normal(base_run  * (1 + decay * 0.8), 0.4)
            str_noise    = np.random.normal(base_strength * (1 - decay * 0.7), 2)
        else:
            rhr_noise    = np.random.normal(base_rhr,      2)
            sleep_noise  = np.random.normal(base_sleep,    0.3)
            wellness_noise = np.random.normal(base_wellness, 0.4)
            run_noise    = np.random.normal(base_run,      0.3)
            str_noise    = np.random.normal(base_strength, 1.5)

        label = 1 if (overtrain and week >= 6) else 0

        rows.append({
            "recruit_id":       recruit_id,
            "day":              day,
            "week":             week,
            "session_duration": round(duration, 1),
            "session_rpe":      round(np.clip(rpe, 1, 10), 2),
            "training_load":    round(t_load, 1),
            "resting_hr":       round(np.clip(rhr_noise, 45, 100), 1),
            "sleep_hours":      round(np.clip(sleep_noise, 4, 10), 1),
            "wellness_score":   round(np.clip(wellness_noise, 1, 10), 1),
            "run_time_min":     round(np.clip(run_noise, 9, 22), 2),
            "strength_score":   round(np.clip(str_noise, 20, 100), 1),
            "ots_label":        label,
        })

    return pd.DataFrame(rows)


def generate_dataset(save_path: str = "data/recruits_raw.csv") -> pd.DataFrame:
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    frames = []
    n_overtrain = int(N_RECRUITS * OVERTRAIN_FRAC)

    for rid in range(N_RECRUITS):
        overtrain = rid < n_overtrain
        frames.append(_generate_recruit(rid, overtrain))

    df = pd.concat(frames, ignore_index=True)
    df.to_csv(save_path, index=False)
    print(f"[DataGen] Saved {len(df):,} records for {N_RECRUITS} recruits → {save_path}")
    return df


if __name__ == "__main__":
    generate_dataset()