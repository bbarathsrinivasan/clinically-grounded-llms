"""Build the formal 4-week multi-week dataset: GLOBEM (INS-W_2..4), CED, HRV, LifeSnaps.

One sample = 28 consecutive days ending on a PHQ-4 label day, carrying that one label.
LifeSnaps has no PHQ-4: its label is imputed with Dhriti Krishnan's k-NN rule
(phq4_similarity_mapping/) from the last 7 days' sleep, so it is not a measured label.

Feature definitions, units, sensor masks and hard bounds follow the project catalog
(reference_injection/catalog/{daily_sources,ced_daily_sources,feature_contracts}.yaml), encoded below.
Values outside a hard bound, or from a sensor the catalog marks as not running, become null.

Selection, per subject:
  1. a day is observed when >= OBS_FRAC of the source's features are non-null;
  2. a label qualifies when its window has >= MIN_DAYS observed days and >= MIN_LAST in
     the final 7;
  3. qualifying labels are taken oldest first, keeping one only if its window starts after
     the previous kept window ends, so no two samples share a day.

Earlier PHQ-4 answers inside a window are in `label_context`, which must not reach a model
input (previous-label persistence alone beats every sensing condition we have tested).

Paths: raw data is read from $CAPSTONE_DATA_ROOT (default: ../data); outputs go to
$MULTIWEEK_OUT (default: ./output). See README.md for the expected layout.

Outputs (individual-level data, keep local): multiweek_4wk.json, multiweek_4wk_index.csv,
build_report.json
"""
from __future__ import annotations

import json
import os
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("CAPSTONE_DATA_ROOT", HERE.parent / "data")).resolve()
OUT = Path(os.environ.get("MULTIWEEK_OUT", HERE / "output"))

WINDOW, MIN_DAYS, MIN_LAST, OBS_FRAC = 28, 20, 5, 0.5
COVID_START, POST_START = pd.Timestamp("2020-03-01"), pd.Timestamp("2021-01-01")

# feature -> (unit, hard bound)
G_ROOT = ROOT / "GLOBEM/physionet.org/files/globem/1.1"
G_WAVES = ["INS-W_2", "INS-W_3", "INS-W_4"]  # INS-W_1 has no PHQ-4
G_FEATS = {
    "sleep.csv": {
        "f_slp:fitbit_sleep_summary_rapids_sumdurationasleepmain:allday": ("sleep_duration_min", "min", (0, 1440)),
        "f_slp:fitbit_sleep_summary_rapids_avgefficiencymain:allday": ("sleep_efficiency", "percent", (0, 100)),
        "f_slp:fitbit_sleep_summary_rapids_firstbedtimemain:allday": ("bedtime_min", "min_since_prev_midnight", (660, 2160)),
        "f_slp:fitbit_sleep_summary_rapids_sumdurationawakemain:allday": ("wake_after_sleep_min", "min", (0, 1440)),
    },
    "location.csv": {"f_loc:phone_locations_barnett_hometime:allday": ("home_time_min", "min", (0, 1440))},
    "screen.csv": {
        "f_screen:phone_screen_rapids_sumdurationunlock:allday": ("screen_total_min", "min", (0, 1440)),
        "f_screen:phone_screen_rapids_sumdurationunlock:night": ("screen_night_min", "min", (0, 360)),
        "f_screen:phone_screen_rapids_countepisodeunlock:allday": ("screen_unlocks", "count", (0, 2000)),
    },
    "bluetooth.csv": {"f_blue:phone_bluetooth_rapids_uniquedevices:allday": ("bt_unique_devices", "count", (0, 100000))},
}

# CED sensing.csv: name -> (column, factor, unit, hard, mask_when). Stress/social_level are
# EMA self-report, not sensing, and are left out.
CED_FEATS = {
    # Sleep is inferred from phone inactivity, so an untouched phone reads as sleep: >14 h is
    # the dead-phone signature (ced_daily_sources.yaml), and a day with zero unlocks means the
    # phone was not with the person.
    "sleep_duration": ("sleep_duration", 1.0, "h", (0, 24),
                       "quality_activity < 12 or sleep_duration > 14 or unlock_num_ep_0 == 0"),
    "walking_min": ("act_walking_ep_0", 1 / 60, "min", (0, 1440), "is_ios == 0 or quality_activity == 0"),
    "home_time_min": ("loc_home_dur", 60.0, "min", (0, 1440), "quality_loc == 0"),
    "conversation_min": ("audio_convo_duration_ep_0", 1 / 60, "min", (0, 1440), "quality_audio == 0"),
    "calls_out": ("call_out_num_ep_0", 1.0, "count", (0, 1000), None),
    "screen_total_min": ("unlock_duration_ep_0", 1 / 60, "min", (0, 1440), None),
    "screen_unlocks": ("unlock_num_ep_0", 1.0, "count", (0, 2000), None),
}

# HRV: diary columns (unit as emitted) and sensor 5-minute epochs averaged per UTC day.
HRV_DIARY = {
    "sleep_duration": ("sleep_duration", 1.0, "h", (0, 24)),
    "sleep_efficiency": ("sleep_efficiency", 100.0, "percent", (0, 100)),  # fraction -> percent, as GLOBEM
    "sleep_latency": ("sleep_latency", 60.0, "min", (0, 1440)),            # diary hours -> min
    "waso": ("waso", 1.0, "min", (0, 1440)),                               # already minutes (B6)
    "in_bed_duration": ("in_bed_duration", 1.0, "h", (0, 24)),
    "bedtime": ("go2bed", 1.0, "min_since_prev_midnight", (660, 2160)),
}
HRV_SENSOR = {
    "HR": ("HR", "bpm", (20, 220)),
    "rmssd": ("rmssd", "ms", (0, 500)),
    "sdnn": ("sdnn", "ms", (0, 500)),
    "pnn50": ("pnn50", "fraction", (0, 1)),
    "lf_hf": ("lf/hf", "ratio", (0, 100)),
}


# LifeSnaps daily Fitbit export: name -> (columns summed, factor, unit, hard bound, mask group).
# Activity is masked on non-wear days (no heart rate, or the whole day scored sedentary).
LS_DAILY = ROOT / "LifeSnaps/data/csv_rais_anonymized/daily_fitbit_sema_df_unprocessed.csv"
LS_SURVEYS = [ROOT / "LifeSnaps/data/scored_surveys/stai.csv",
              ROOT / "LifeSnaps/data/scored_surveys/panas.csv"]
LS_FEATS = {
    "sleep_duration_min": (["minutesAsleep"], 1.0, "min", (0, 1440), None),
    "sleep_efficiency": (["sleep_efficiency"], 1.0, "percent", (0, 100), None),
    "wake_after_sleep_min": (["minutesAwake"], 1.0, "min", (0, 1440), None),
    "sleep_latency": (["minutesToFallAsleep"], 1.0, "min", (0, 1440), None),
    "in_bed_duration": (["sleep_duration"], 1 / 3.6e6, "h", (0, 24), None),  # ms -> h
    "steps": (["steps"], 1.0, "count", (0, 100000), "activity"),
    "sedentary_min": (["sedentary_minutes"], 1.0, "min", (0, 1440), "activity"),
    "active_min": (["lightly_active_minutes", "moderately_active_minutes", "very_active_minutes"],
                   1.0, "min", (0, 1440), "activity"),
    "HR": (["bpm"], 1.0, "bpm", (20, 220), None),
    "resting_hr": (["resting_hr"], 1.0, "bpm", (20, 220), None),
    "rmssd": (["rmssd"], 1.0, "ms", (0, 500), None),
}
# Dhriti Krishnan's k-NN rule, unchanged: GLOBEM reference from the anchor it was written
# against; CED reference (sleep hours only) from the integrated anchor holding the 40
# labels it produced (validate.py reproduces those 40 from the raw daily file).
LS_RULE_DIR = HERE / "phq4_similarity_mapping"
LS_REF_GLOBEM = ROOT / "reference_injection/output/anchored_dataset.json"
LS_REF_CED = ROOT / "reference_injection/output/anchored_with_lifesnaps_phq4.json"
LS_K = 5


def bound(s: pd.Series, lo_hi) -> pd.Series:
    lo, hi = lo_hi
    return s.where((s >= lo) & (s <= hi))


def band(phq4: float) -> str:
    return "minimal" if phq4 <= 2 else "mild" if phq4 <= 5 else "moderate" if phq4 <= 8 else "severe"


def era(d: pd.Timestamp) -> str:
    return "pre" if d < COVID_START else "covid" if d < POST_START else "post"


def round_half_up(x: float) -> float:
    return float(np.floor(x + 0.5))


def phq4_from_phq9_gad7(phq9: float, gad7: float) -> float:
    """M2b (PHQ4_HRV_MAPPING_NOTES.md §11.1): cut-point anchored PHQ-2 + GAD-2."""
    phq2 = np.interp(phq9, [0, 5, 10, 15, 27], [0, 1.5, 3, 4.5, 6])
    gad2 = np.interp(gad7, [0, 5, 10, 15, 21], [0, 1.5, 3, 4.5, 6])
    return round_half_up(phq2 + gad2)


# ---------------------------------------------------------------------------- sources

def globem():
    daily, labels, units, masked = [], [], {}, Counter()
    for wave in G_WAVES:
        parts = []
        for fname, cols in G_FEATS.items():
            df = pd.read_csv(G_ROOT / wave / "FeatureData" / fname, usecols=["pid", "date", *cols])
            for col, (name, unit, hard) in cols.items():
                units[name] = unit
                b = bound(df[col], hard)
                masked[name] += int(df[col].notna().sum() - b.notna().sum())
                df[name] = b
            parts.append(df.set_index(["pid", "date"])[[c[0] for c in cols.values()]])
        d = pd.concat(parts, axis=1).reset_index()
        d["wave"] = wave
        daily.append(d)
        e = pd.read_csv(G_ROOT / wave / "SurveyData" / "ema.csv", usecols=["pid", "date", "phq4_EMA"])
        e = e.dropna().rename(columns={"phq4_EMA": "phq4"})
        e["wave"] = wave
        labels.append(e)
    daily = pd.concat(daily, ignore_index=True)
    labels = pd.concat(labels, ignore_index=True)
    labels["label_source"] = "measured_phq4"
    labels["label_detail"] = None
    return daily, labels, units, masked


def ced():
    spec = CED_FEATS
    cols = ["uid", "day", "is_ios", "quality_activity", "quality_audio", "quality_loc"]
    cols += [v[0] for v in spec.values()]
    raw = pd.read_csv(ROOT / "CED_raw/Sensing/sensing.csv", usecols=cols)
    d = pd.DataFrame({"pid": raw.uid, "date": pd.to_datetime(raw.day.astype(str), format="%Y%m%d")})
    units, masked = {}, Counter()
    for name, (col, factor, unit, hard, mask_when) in spec.items():
        units[name] = unit
        v = raw[col] * factor
        n0 = v.notna().sum()
        if mask_when:
            v = v.mask(raw.eval(mask_when))
        v = bound(v, hard)
        masked[name] += int(n0 - v.notna().sum())
        d[name] = v
    d["wave"] = "ced"
    e = pd.read_csv(ROOT / "CED_raw/EMA/general_ema.csv", usecols=["uid", "day", "phq4_score"]).dropna()
    e = e.rename(columns={"uid": "pid", "day": "date", "phq4_score": "phq4"})
    e["date"] = pd.to_datetime(e.date.astype(str), format="%Y%m%d")
    e["wave"] = "ced"
    e["label_source"] = "measured_phq4"
    e["label_detail"] = None
    return d, e, units, masked


def hrv():
    units, masked = {}, Counter()
    diary = pd.read_csv(ROOT / "HRV/data/sleep_diary.csv")
    clock = pd.to_timedelta(diary.go2bed).dt.total_seconds() / 60
    diary["go2bed"] = clock.where(clock >= 720, clock + 1440)
    d = pd.DataFrame({"pid": diary.userId, "date": pd.to_datetime(diary.date)})
    for name, (col, factor, unit, hard) in HRV_DIARY.items():
        units[name] = unit
        v = diary[col] * factor
        b = bound(v, hard)
        masked[name] += int(v.notna().sum() - b.notna().sum())
        d[name] = b.values

    # deviceId == userId (reference_injection/catalog/crosswalk_hrv_ids.csv: identity on all 49).
    s = pd.read_csv(ROOT / "HRV/data/sensor_hrv_filtered.csv",
                    usecols=["deviceId", "ts_start", *[v[0] for v in HRV_SENSOR.values()]])
    s["date"] = pd.to_datetime(s.ts_start, unit="ms").dt.normalize()  # UTC day (catalog)
    s = s.rename(columns={"deviceId": "pid", **{v[0]: k for k, v in HRV_SENSOR.items()}})
    s = s.groupby(["pid", "date"])[list(HRV_SENSOR)].mean().reset_index()
    for name, (_, unit, hard) in HRV_SENSOR.items():
        units[name] = unit
        b = bound(s[name], hard)
        masked[name] += int(s[name].notna().sum() - b.notna().sum())
        s[name] = b
    d = d.merge(s, on=["pid", "date"], how="left")  # diary days define the study period
    d["wave"] = "hrv"

    # One label per subject: PHQ-9/GAD-7 at study end, dated to the last diary day.
    sv = pd.read_csv(ROOT / "HRV/data/survey.csv")
    last = d.groupby("pid").date.max()
    labels = pd.DataFrame({
        "pid": sv.deviceId,
        "date": sv.deviceId.map(last),
        "phq4": [phq4_from_phq9_gad7(p, g) for p, g in zip(sv.PHQ9_F, sv.GAD7_F)],
        "wave": "hrv",
        "label_source": "derived_from_phq9_gad7_m2b",
        "label_detail": [{"phq9_final": float(p), "gad7_final": float(g)} for p, g in zip(sv.PHQ9_F, sv.GAD7_F)],
    })
    return d, labels.dropna(subset=["date"]), units, masked


def lifesnaps_imputer():
    """Dhriti Krishnan's rule: k-NN on 7-day sleep means against GLOBEM (duration, efficiency,
    WASO) and CED (duration), inverse-distance weighted, equal average, rounded half up."""
    sys.path.insert(0, str(LS_RULE_DIR))
    from feature_config import CED_FEATURES, GLOBEM_FEATURES
    from matching import build_reference_index, match_one
    from similarity_pipeline import source_result

    ref = lambda path, src: [r for r in json.loads(path.read_text()) if r.get("source") == src]
    g_idx = build_reference_index("GLOBEM", ref(LS_REF_GLOBEM, "globem"), GLOBEM_FEATURES, LS_K)
    c_idx = build_reference_index("CED", ref(LS_REF_CED, "ced"), CED_FEATURES, LS_K)

    def impute(week: dict):
        """week: {field: {"D1".."D7": value}}. None unless all 7 days of the GLOBEM features."""
        g = match_one(g_idx, week)
        if g is None:
            return None
        r = source_result(g, match_one(c_idx, week))
        return r["phq4_score"], {
            "rule": "knn_k5_globem_ced_sleep (phq4_similarity_mapping)",
            "continuous_estimate": round(r["phq4_continuous_estimate"], 4),
            "globem_estimate": round(r["phq4_globem_estimate"], 4),
            "ced_estimate": None if r["phq4_college_estimate"] is None
            else round(r["phq4_college_estimate"], 4),
            "globem_nearest_distance": round(r["phq4_nearest_distance"]["globem"], 4),
        }
    return impute, {"globem_reference_weeks": len(g_idx.records),
                    "ced_reference_weeks": len(c_idx.records)}


def lifesnaps():
    """Daily Fitbit; one imputed label per STAI/PANAS submission day (the rule's label
    days), from the 7 days ending on it."""
    raw = pd.read_csv(LS_DAILY, parse_dates=["date"])
    nonwear = raw.bpm.isna() | (raw.sedentary_minutes >= 1440)
    d = pd.DataFrame({"pid": raw.id, "date": raw.date})
    units, masked = {}, Counter()
    for name, (cols, factor, unit, hard, group) in LS_FEATS.items():
        units[name] = unit
        v = raw[cols].sum(axis=1, min_count=len(cols)) * factor
        n0 = v.notna().sum()
        if group == "activity":
            v = v.mask(nonwear)
        v = bound(v, hard)
        masked[name] += int(n0 - v.notna().sum())
        d[name] = v
    d["wave"] = "lifesnaps"

    days = pd.concat([pd.read_csv(p, usecols=["user_id", "submitdate"]) for p in LS_SURVEYS])
    days = pd.DataFrame({"pid": days.user_id,
                         "date": pd.to_datetime(days.submitdate).dt.normalize()}).drop_duplicates()
    impute, ref_n = lifesnaps_imputer()
    by_pid = {pid: g.set_index("date") for pid, g in d.groupby("pid")}
    rule_feats = ["sleep_duration_min", "sleep_efficiency", "wake_after_sleep_min"]
    rows, skipped = [], Counter()
    for pid, date in days.sort_values(["pid", "date"]).itertuples(index=False):
        g = by_pid.get(pid)
        if g is None:
            skipped["no_sensing"] += 1
            continue
        w = g.reindex(pd.date_range(end=date, periods=7))
        out = impute({f: {f"D{i + 1}": float(x) for i, x in enumerate(w[f])} for f in rule_feats})
        if out is None:
            skipped["label_week_incomplete"] += 1
            continue
        rows.append({"pid": pid, "date": date, "phq4": float(out[0]), "wave": "lifesnaps",
                     "label_source": "imputed_knn_globem_ced_sleep", "label_detail": out[1]})
    labels = pd.DataFrame(rows)
    labels.attrs["imputation"] = {"survey_days": len(days), **dict(skipped),
                                  "labelled_days": len(labels), **ref_n, "k": LS_K}
    return d, labels, units, masked


# ---------------------------------------------------------------------------- windows

def clean_val(x):
    return None if pd.isna(x) else round(float(x), 4)


def select(source: str, daily: pd.DataFrame, labels: pd.DataFrame, units: dict):
    feats = list(units)
    daily = daily.copy()
    daily["date"] = pd.to_datetime(daily.date)
    labels = labels.copy()
    labels["date"] = pd.to_datetime(labels.date)
    n_raw = len(labels)
    labels = labels.drop_duplicates(["pid", "date"], keep="last")  # last answer of the day wins
    assert labels.phq4.between(0, 12).all() and (labels.phq4 % 1 == 0).all()
    # A subject's daily rows are unique per date (GLOBEM pids do not repeat across waves).
    assert not daily.duplicated(["pid", "date"]).any()
    daily["observed"] = daily[feats].notna().mean(axis=1) >= OBS_FRAC

    by_pid = {pid: g.set_index("date") for pid, g in daily.groupby("pid")}
    reasons, records = Counter(), []
    for pid, lab in labels.sort_values(["pid", "date"]).groupby("pid", sort=True):
        g = by_pid.get(pid)
        kept_end = None
        for row in lab.itertuples():
            if g is None:
                reasons["no_sensing"] += 1
                continue
            days = pd.date_range(end=row.date, periods=WINDOW)
            w = g.reindex(days)
            obs = (w.observed == True).to_numpy()
            if obs.sum() < MIN_DAYS or obs[-7:].sum() < MIN_LAST:
                reasons["incomplete_window"] += 1
                continue
            if kept_end is not None and days[0] <= kept_end:
                reasons["overlaps_previous_sample"] += 1
                continue
            kept_end = row.date
            reasons["selected"] += 1
            prior = lab[(lab.date >= days[0]) & (lab.date < row.date)]
            records.append({
                "source": source,
                "subject_id": str(pid),
                "wave": row.wave,
                "window_start": days[0].strftime("%Y-%m-%d"),
                "window_end": row.date.strftime("%Y-%m-%d"),
                "label_date": row.date.strftime("%Y-%m-%d"),
                "window_start_weekday": days[0].day_name(),
                "phq4_score": float(row.phq4),
                "phq4_band": band(row.phq4),
                "label_source": row.label_source,
                "covid_era": era(row.date),
                "features": feats,
                "units": units,
                "daily": {f: [clean_val(x) for x in w[f]] for f in feats},
                "weekly": {f: [{"mean": clean_val(w[f].iloc[k * 7:(k + 1) * 7].mean()),
                                "n_days": int(w[f].iloc[k * 7:(k + 1) * 7].notna().sum())}
                               for k in range(4)] for f in feats},
                "coverage": {
                    "observed_days": int(obs.sum()),
                    "last_week_observed_days": int(obs[-7:].sum()),
                    "feature_days": {f: int(w[f].notna().sum()) for f in feats},
                },
                # NOT model input: earlier labels in the window and label derivation inputs.
                "label_context": {
                    "prior_phq4_in_window": [
                        {"day_index": int((d - days[0]).days), "phq4": float(p)}
                        for d, p in zip(prior.date, prior.phq4)],
                    "label_detail": row.label_detail,
                },
            })
    report = {"labels_raw": n_raw, "labels_after_dedupe": len(labels),
              "label_subjects": int(labels.pid.nunique()), "outcomes": dict(reasons)}
    return records, report


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    all_records, report = [], {
        "config": {"window_days": WINDOW, "min_observed_days": MIN_DAYS,
                   "min_last_week_observed_days": MIN_LAST, "observed_day_feature_share": OBS_FRAC,
                   "globem_waves": G_WAVES, "excluded": {"globem INS-W_1": "no PHQ-4"}},
        "sources": {}}
    for name, fn in [("globem", globem), ("ced", ced), ("hrv", hrv), ("lifesnaps", lifesnaps)]:
        daily, labels, units, masked = fn()
        recs, rep = select(name, daily, labels, units)
        if "imputation" in labels.attrs:
            rep["label_imputation"] = labels.attrs["imputation"]
        rep["values_nulled_by_mask_or_bound"] = dict(masked)
        rep["samples"] = len(recs)
        rep["subjects"] = len({r["subject_id"] for r in recs})
        rep["bands"] = dict(Counter(r["phq4_band"] for r in recs))
        rep["covid_era"] = dict(Counter(r["covid_era"] for r in recs))
        rep["feature_fill"] = {f: round(sum(r["coverage"]["feature_days"][f] for r in recs)
                                        / max(1, WINDOW * len(recs)), 3) for f in units}
        report["sources"][name] = rep
        all_records += recs
        print(f"{name}: {rep['samples']} samples / {rep['subjects']} subjects  {rep['outcomes']}")

    all_records.sort(key=lambda r: (r["source"], r["subject_id"], r["window_end"]))
    per_subject = Counter((r["source"], r["subject_id"]) for r in all_records)
    for r in all_records:
        n = per_subject[(r["source"], r["subject_id"])]
        # Stable across rebuilds: one window per subject end date (windows never overlap).
        r["sample_id"] = f"mw4_{r['source']}_{r['subject_id']}_{r['window_end'].replace('-', '')}"
        r["subject_n_samples"] = n
        r["subject_weight"] = round(1 / n, 6)  # each subject sums to 1
    lead = ["sample_id", "source", "subject_id"]
    all_records = [{k: r[k] for k in lead} | {k: v for k, v in r.items() if k not in lead}
                   for r in all_records]

    (OUT / "multiweek_4wk.json").write_text(json.dumps(all_records, indent=1, allow_nan=False))
    idx_cols = ["sample_id", "source", "subject_id", "wave", "window_start", "window_end",
                "phq4_score", "phq4_band", "label_source", "covid_era",
                "subject_n_samples", "subject_weight"]
    idx = pd.DataFrame([{k: r[k] for k in idx_cols} | {
        "observed_days": r["coverage"]["observed_days"],
        "last_week_observed_days": r["coverage"]["last_week_observed_days"],
        "n_prior_phq4_in_window": len(r["label_context"]["prior_phq4_in_window"])}
        for r in all_records])
    idx.to_csv(OUT / "multiweek_4wk_index.csv", index=False)
    report["total"] = {"samples": len(all_records), "subjects": len(per_subject),
                       "bands": dict(Counter(r["phq4_band"] for r in all_records))}
    (OUT / "build_report.json").write_text(json.dumps(report, indent=1))
    print("total", report["total"])


if __name__ == "__main__":
    main()
