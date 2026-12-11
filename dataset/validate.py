"""Check $MULTIWEEK_OUT/multiweek_4wk.json against the dataset contract. Exits non-zero on failure.

Labels are re-read from the raw files rather than trusted from build.py.
"""
import json
import sys
from collections import Counter, defaultdict

import pandas as pd

from build import (CED_FEATS, G_FEATS, G_ROOT, G_WAVES, HRV_DIARY, HRV_SENSOR, LS_DAILY,
                   LS_FEATS, LS_REF_CED, LS_SURVEYS, MIN_DAYS, MIN_LAST, OBS_FRAC, OUT, ROOT, WINDOW,
                   band, lifesnaps_imputer, phq4_from_phq9_gad7)

failures = []


def check(ok, msg):
    if not ok:
        failures.append(msg)


def strict(c):
    raise ValueError(f"non-JSON constant {c}")


recs = json.loads((OUT / "multiweek_4wk.json").read_text(), parse_constant=strict)
idx = pd.read_csv(OUT / "multiweek_4wk_index.csv")

hard = {name: h for cols in G_FEATS.values() for name, _, h in cols.values()}
hard_by_src = {
    "globem": hard,
    "ced": {k: v[3] for k, v in CED_FEATS.items()},
    "hrv": {**{k: v[3] for k, v in HRV_DIARY.items()}, **{k: v[2] for k, v in HRV_SENSOR.items()}},
    "lifesnaps": {k: v[3] for k, v in LS_FEATS.items()},
}

# raw labels
g = pd.concat([pd.read_csv(G_ROOT / w / "SurveyData/ema.csv", usecols=["pid", "date", "phq4_EMA"])
               .dropna() for w in G_WAVES])
g_lab = g.drop_duplicates(["pid", "date"], keep="last").set_index(["pid", "date"]).phq4_EMA
c = pd.read_csv(ROOT / "CED_raw/EMA/general_ema.csv", usecols=["uid", "day", "phq4_score"]).dropna()
c["day"] = pd.to_datetime(c.day.astype(str), format="%Y%m%d").dt.strftime("%Y-%m-%d")
c_lab = c.drop_duplicates(["uid", "day"], keep="last").set_index(["uid", "day"]).phq4_score
sv = pd.read_csv(ROOT / "HRV/data/survey.csv").set_index("deviceId")

# LifeSnaps: re-impute from the raw daily file. The imputer must first reproduce the 40
# labels Dhriti Krishnan's pipeline produced (integrated anchor), week by week.
ls_raw = pd.read_csv(LS_DAILY, parse_dates=["date"]).set_index(["id", "date"]).sort_index()
ls_days = pd.concat([pd.read_csv(p, usecols=["user_id", "submitdate"]) for p in LS_SURVEYS])
ls_days = set(zip(ls_days.user_id, pd.to_datetime(ls_days.submitdate).dt.strftime("%Y-%m-%d")))
impute, _ = lifesnaps_imputer()
LS_RULE_COLS = {"sleep_duration_min": "minutesAsleep", "sleep_efficiency": "sleep_efficiency",
                "wake_after_sleep_min": "minutesAwake"}


def ls_reimpute(pid, end):
    days = pd.date_range(end=end, periods=7)
    w = ls_raw.loc[pid].reindex(days)
    week = {f: {f"D{i + 1}": float(x) for i, x in enumerate(w[c])} for f, c in LS_RULE_COLS.items()}
    out = impute(week)
    return None if out is None else out[0]


ls_ref = [r for r in json.loads(LS_REF_CED.read_text()) if r["source"] == "lifesnaps"]
check(len(ls_ref) == 40, "reference LifeSnaps set is not 40 records")
for r in ls_ref:
    check(ls_reimpute(r["subject_id"], r["window"].split("_")[1]) == r["phq4_score"],
          f"{r['sample_id']}: imputer does not reproduce the reference label")

check(len(recs) == len(idx), "index row count differs from JSON")
check(len({r["sample_id"] for r in recs}) == len(recs), "duplicate sample_id")
check(idx.sample_id.tolist() == [r["sample_id"] for r in recs], "index order differs from JSON")

windows = defaultdict(list)
subj_src = defaultdict(set)
weights = defaultdict(float)
for r in recs:
    sid = r["sample_id"]
    s, e = pd.Timestamp(r["window_start"]), pd.Timestamp(r["window_end"])
    check((e - s).days == WINDOW - 1, f"{sid}: window length")
    check(r["label_date"] == r["window_end"], f"{sid}: label not on last day")
    p = r["phq4_score"]
    check(p == int(p) and 0 <= p <= 12, f"{sid}: phq4 {p}")
    check(r["phq4_band"] == band(p), f"{sid}: band")
    check(r["source"] in ("globem", "ced", "hrv", "lifesnaps"), f"{sid}: source {r['source']}")
    check(r["wave"] != "INS-W_1", f"{sid}: INS-W_1 present")
    check(sid == f"mw4_{r['source']}_{r['subject_id']}_{r['window_end'].replace('-', '')}",
          f"{sid}: sample_id format")
    if r["source"] == "ced":
        for v, u in zip(r["daily"]["sleep_duration"], r["daily"]["screen_unlocks"]):
            check(v is None or (v <= 14 and u != 0), f"{sid}: dead-phone sleep not masked")

    # label matches raw
    if r["source"] == "globem":
        check(g_lab.get((r["subject_id"], r["label_date"])) == p, f"{sid}: label != raw GLOBEM")
    elif r["source"] == "ced":
        check(c_lab.get((r["subject_id"], r["label_date"])) == p, f"{sid}: label != raw CED")
    elif r["source"] == "lifesnaps":
        check((r["subject_id"], r["label_date"]) in ls_days, f"{sid}: label day not a survey day")
        check(ls_reimpute(r["subject_id"], r["label_date"]) == p, f"{sid}: label != re-imputed")
        check(r["label_source"] == "imputed_knn_globem_ced_sleep", f"{sid}: label_source")
    else:
        row = sv.loc[r["subject_id"]]
        check(phq4_from_phq9_gad7(row.PHQ9_F, row.GAD7_F) == p, f"{sid}: label != M2b(raw HRV)")

    # arrays, bounds, coverage, weekly
    feats = r["features"]
    check(set(feats) == set(r["daily"]) == set(r["units"]) == set(hard_by_src[r["source"]]),
          f"{sid}: feature set")
    obs = []
    for d in range(WINDOW):
        vals = [r["daily"][f][d] for f in feats]
        obs.append(sum(v is not None for v in vals) / len(feats) >= OBS_FRAC)
    for f in feats:
        arr = r["daily"][f]
        check(len(arr) == WINDOW, f"{sid}: {f} length")
        lo, hi = hard_by_src[r["source"]][f]
        check(all(v is None or lo <= v <= hi for v in arr), f"{sid}: {f} out of bounds")
        check(r["coverage"]["feature_days"][f] == sum(v is not None for v in arr), f"{sid}: {f} days")
        for k, wk in enumerate(r["weekly"][f]):
            part = [v for v in arr[k * 7:(k + 1) * 7] if v is not None]
            check(wk["n_days"] == len(part), f"{sid}: {f} week {k} n")
            if part:
                check(abs(wk["mean"] - sum(part) / len(part)) < 1e-3, f"{sid}: {f} week {k} mean")
            else:
                check(wk["mean"] is None, f"{sid}: {f} week {k} empty mean")
    check(r["coverage"]["observed_days"] == sum(obs) >= MIN_DAYS, f"{sid}: observed days")
    check(r["coverage"]["last_week_observed_days"] == sum(obs[-7:]) >= MIN_LAST, f"{sid}: last week")
    check(all(0 <= x["day_index"] < WINDOW - 1 for x in r["label_context"]["prior_phq4_in_window"]),
          f"{sid}: prior label outside window")

    windows[(r["source"], r["subject_id"])].append((s, e))
    subj_src[r["subject_id"]].add(r["source"])
    weights[(r["source"], r["subject_id"])] += r["subject_weight"]

for key, ws in windows.items():
    ws.sort()
    for (s0, e0), (s1, e1) in zip(ws, ws[1:]):
        check(s1 > e0, f"{key}: overlapping windows {e0.date()} / {s1.date()}")
check(all(len(v) == 1 for v in subj_src.values()), "subject id appears in two sources")
check(all(abs(w - 1) < 1e-4 for w in weights.values()), "subject weights do not sum to 1")

print(f"{len(recs)} samples, {len(windows)} subjects;",
      dict(Counter(r["source"] for r in recs)))
if failures:
    print(f"FAILED: {len(failures)} checks")
    for f in failures[:30]:
        print("  ", f)
    sys.exit(1)
print("all checks passed")
