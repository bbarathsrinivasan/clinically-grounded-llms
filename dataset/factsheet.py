"""Per-sample fact sheets for summarizer reward construction (spec factsheet.2).

Reward-side only and label-blind: reads a sample's daily arrays, never phq4_score or
label_context. Facts compare week 4 (days 22-28) with the person's own weeks 1-3 and with
published clinical ranges (catalog/clinical_ranges.yaml). No cohort stats.

    python3 factsheet.py --samples <sample_id> <sample_id>   # writes $MULTIWEEK_OUT/factsheets/trial/
    python3 factsheet.py --source lifesnaps                   # writes $MULTIWEEK_OUT/factsheets/v2/lifesnaps/

Reads $MULTIWEEK_OUT/multiweek_4wk.json (default: ./output), as written by build.py.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import yaml
from scipy.stats import kendalltau

HERE = Path(__file__).parent
OUT = Path(os.environ.get("MULTIWEEK_OUT", HERE / "output"))
SPEC = yaml.safe_load((HERE / "factsheet_spec.yaml").read_text())
ANCHORS = yaml.safe_load((HERE / "catalog/clinical_ranges.yaml").read_text())["anchors"]
LABEL_FIELDS = {"phq4_score", "phq4_band", "label_context", "label_source"}


# ---------------------------------------------------------------------------- helpers

def fmt(v, kind):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return None
    if kind == "clock":
        m = int(round(v)) % 1440
        return f"{m // 60:02d}:{m % 60:02d}"
    if kind == "hours_from_min":
        return f"{v / 60:.1f} h"
    if kind == "hours":
        return f"{v:.1f} h"
    if kind == "percent":
        return f"{v:.0f}%"
    if kind == "fraction_pct":
        return f"{v * 100:.0f}%"
    if kind == "minutes":
        return f"{v:.0f} min"
    if kind == "ms":
        return f"{v:.0f} ms"
    if kind == "bpm":
        return f"{v:.0f} bpm"
    if kind == "ratio":
        return f"{v:.2f}"
    return f"{v:.0f}"


def fmt_diff(d, kind):
    sign = "+" if d >= 0 else "-"
    if kind == "clock":
        return f"{sign}{abs(d):.0f} min"
    return sign + fmt(abs(d), kind)


def cap(s):
    return s[:1].upper() + s[1:]


def be(spec):
    return "were" if spec.get("plural") else "was"


def r(x, n=3):
    return None if x is None or np.isnan(x) else round(float(x), n)


def band_of(value, anchor):
    value = round(value, 4)  # catalog factors are rounded (1/60 -> 0.0166666667); 540 min must band as 9 h
    for b in anchor["bands"]:
        ok = all([
            "lt" not in b or value < b["lt"], "le" not in b or value <= b["le"],
            "gt" not in b or value > b["gt"], "ge" not in b or value >= b["ge"]])
        if ok:
            return b
    return None


def min_effect(spec, base_median):
    me = spec["min_effect"]
    if "rel" not in me:
        return me["abs"]
    return max(min(me["abs"], me["rel"] * abs(base_median)), SPEC["deviation"]["abs_floor"] * me["abs"])


def reliability(nb, nr):
    rel = SPEC["reliability"]
    if nb < rel["baseline_min_days"] or nr < rel["recent_min_days"]:
        return None
    return "ok" if nb >= rel["baseline_ok_days"] and nr >= rel["recent_ok_days"] else "low"


# ---------------------------------------------------------------------------- facts

def trend_fact(feat, spec, x, me, kind, lab, rel):
    """Monotone drift over the 28 days (Kendall), sized as week-4 mean minus week-1 mean."""
    t = SPEC["trend"]
    obs = ~np.isnan(x)
    w1, w4 = x[0:7][obs[0:7]], x[21:28][obs[21:28]]
    if obs.sum() < t["min_days"] or len(w1) < t["min_week_days"] or len(w4) < t["min_week_days"]:
        return None
    tau, p = kendalltau(np.arange(28)[obs], x[obs])
    change = float(w4.mean() - w1.mean())
    if not (p < t["p_max"] and abs(change) >= me and np.sign(change) == np.sign(tau)):
        return None
    up = change > 0
    word = ("later" if up else "earlier") if kind == "clock" else ("rose" if up else "fell")
    return {
        "type": "trend", "feature": feat, "period": "window", "direction": "up" if up else "down",
        "values": {"week1_mean": r(w1.mean()), "week4_mean": r(w4.mean()),
                   "week4_minus_week1": r(change), "kendall_tau": r(tau, 3), "p": r(p, 4)},
        "salience": "should", "reliability": rel,
        "statement": (f"{cap(lab)} drifted {word} across the 4 weeks" if kind == "clock" else
                      f"{cap(lab)} {word} steadily across the 4 weeks") +
                     f", from {fmt(w1.mean(), kind)} in week 1 to {fmt(w4.mean(), kind)} in week 4."}


def feature_facts(feat, spec, arr):
    b0, b1 = SPEC["periods"]["baseline"]
    r0, r1 = SPEC["periods"]["recent"]
    x = np.array([np.nan if v is None else v for v in arr], dtype=float)
    base, rec = x[b0:b1], x[r0:r1]
    base_o, rec_o = base[~np.isnan(base)], rec[~np.isnan(rec)]
    nb, nr = len(base_o), len(rec_o)
    kind = spec["display"]
    lab = spec["label"]
    facts, ref = [], {"label": lab, "baseline_days": nb, "recent_days": nr}

    if nb + nr == 0:
        return facts, ref | {"available": False}
    ref["available"] = True
    if nb:
        med = float(np.median(base_o))
        mad = float(np.median(np.abs(base_o - med)))
        ref |= {"baseline_median": r(med), "baseline_mad": r(mad), "baseline_display": fmt(med, kind),
                "baseline_range": [r(base_o.min()), r(base_o.max())]}
    if nr:
        ref |= {"recent_mean": r(rec_o.mean()), "recent_display": fmt(rec_o.mean(), kind),
                "recent_range": [r(rec_o.min()), r(rec_o.max())]}
    ref["weekly_means"] = [r(np.nanmean(w)) if np.any(~np.isnan(w)) else None
                           for w in (x[0:7], x[7:14], x[14:21], x[21:28])]

    rel = reliability(nb, nr)
    if rel is None:
        where = "final week" if nr < SPEC["reliability"]["recent_min_days"] else "weeks 1-3"
        facts.append({
            "type": "data_gap", "feature": feat, "period": "recent" if where == "final week" else "baseline",
            "values": {"baseline_days": nb, "recent_days": nr},
            "salience": "should" if nr < SPEC["reliability"]["recent_min_days"] and nb >= 5 else "optional",
            "statement": f"Too little {lab} data to compare the final week with weeks 1-3 "
                         f"({nb}/21 baseline days, {nr}/7 final-week days)."})
        return facts, ref

    # deviation from personal baseline
    me = min_effect(spec, med)
    diff = float(rec_o.mean() - med)
    scale = max(1.4826 * mad, SPEC["deviation"]["scale_floor"] * me)
    z = diff / scale
    ref |= {"diff": r(diff), "robust_z": r(z, 2), "min_effect": r(me)}
    meaningful = abs(diff) >= me
    trend = trend_fact(feat, spec, x, me, kind, lab, rel)
    if trend:
        ref |= {"trend_week1_to_week4": trend["values"]["week4_minus_week1"], "trend_p": trend["values"]["p"]}
    if meaningful and abs(z) >= SPEC["deviation"]["z_should"]:
        direction = "higher" if diff > 0 else "lower"
        if kind == "clock":
            direction = "later" if diff > 0 else "earlier"
        facts.append({
            "type": "baseline_deviation", "feature": feat, "period": "recent_vs_baseline",
            "direction": direction,
            "values": {"recent_mean": r(rec_o.mean()), "baseline_median": r(med), "diff": r(diff),
                       "robust_z": r(z, 2), "pct_change": r(100 * diff / med, 1) if med else None},
            "salience": "must" if abs(z) >= SPEC["deviation"]["z_must"] else "should",
            "reliability": rel,
            "statement": f"Final-week {lab} ({fmt(rec_o.mean(), kind)}) {be(spec)} {direction} than this "
                         f"person's weeks 1-3 typical {fmt(med, kind)} ({fmt_diff(diff, kind)})."})
    elif trend is None:
        facts.append({
            "type": "stable", "feature": feat, "period": "recent_vs_baseline",
            "values": {"recent_mean": r(rec_o.mean()), "baseline_median": r(med), "diff": r(diff),
                       "robust_z": r(z, 2)},
            "salience": "optional", "reliability": rel,
            "statement": f"Final-week {lab} ({fmt(rec_o.mean(), kind)}) {be(spec)} within this person's usual "
                         f"weeks 1-3 range (typical {fmt(med, kind)})."})

    if trend:
        facts.append(trend)

    # variability change
    v = SPEC["variability"]
    if nb >= v["min_days_each"] and nr >= v["min_days_each"]:
        sb, sr = float(np.std(base_o, ddof=1)), float(np.std(rec_o, ddof=1))
        ref |= {"baseline_sd": r(sb), "recent_sd": r(sr)}
        if sb > 0 and (sr / sb >= v["ratio_up"] or sr / sb <= v["ratio_down"]) and max(sb, sr) >= me / 2:
            more = sr > sb
            facts.append({
                "type": "variability_change", "feature": feat, "period": "recent_vs_baseline",
                "direction": "more_variable" if more else "more_regular",
                "values": {"baseline_sd": r(sb), "recent_sd": r(sr), "ratio": r(sr / sb, 2)},
                "salience": spec.get("variability_salience", "optional"), "reliability": rel,
                "statement": f"Day-to-day {lab} {be(spec)} {'more variable' if more else 'more regular'} in the "
                             f"final week (SD {fmt(sr, kind) if kind != 'clock' else f'{sr:.0f} min'} vs "
                             f"{fmt(sb, kind) if kind != 'clock' else f'{sb:.0f} min'})."})

    # clinical range (source-dependent; only where the spec names an anchor)
    if spec.get("anchor"):
        anchor, fac = ANCHORS[spec["anchor"]], spec["anchor_factor"]
        def counts(vals):
            out = {}
            for val in vals:
                lbl = band_of(val * fac, anchor)["label"]
                out[lbl] = out.get(lbl, 0) + 1
            return out
        bm, rm = band_of(med * fac, anchor), band_of(float(rec_o.mean()) * fac, anchor)
        rc, bc = counts(rec_o), counts(base_o)
        direction = {b["label"]: b["direction"] for b in anchor["bands"]}
        unit_day = "days" if spec["anchor"] == "resting_hr_bpm" else "nights"
        by_dir = {d: sum(n for lbl, n in rc.items() if direction[lbl] == d) for d in ("low", "high")}
        has = [d for d in ("low", "high") if d in direction.values()]
        outside = " and ".join(f"{by_dir[d]} {'below' if d == 'low' else 'above'}" for d in has)
        if rm["severity"] == "abnormal" or max(by_dir.values()) >= SPEC["clinical"]["recent_flag_nights"]:
            sal = "must"
        elif rm["severity"] == "borderline" or rm["label"] != bm["label"]:
            sal = "should"
        else:
            sal = "optional"
        facts.append({
            "type": "clinical_range", "feature": feat, "period": "recent",
            "anchor": spec["anchor"], "reference": anchor["normal_statement"],
            "values": {"recent_mean_band": rm["label"], "recent_mean_severity": rm["severity"],
                       "baseline_median_band": bm["label"], "recent_nights_by_band": rc,
                       "baseline_nights_by_band": bc, "recent_nights_below_normal": by_dir["low"],
                       "recent_nights_above_normal": by_dir["high"]},
            "salience": sal, "reliability": rel,
            "statement": f"Final-week {lab} averaged {fmt(rec_o.mean(), kind)}, {rm['text']} "
                         f"(reference: {anchor['normal_statement']}); of {nr} final-week {unit_day}, "
                         f"{outside} the normal band."
                         + ("" if rm["label"] == bm["label"] else f" Weeks 1-3 were '{bm['label']}'.")})
    return facts, ref


def factsheet(sample):
    assert not LABEL_FIELDS & set(sample), "fact sheets must be label-blind"
    src = sample["source"]
    specs = SPEC["features"][src]
    assert set(specs) == set(sample["features"]), f"spec/features mismatch for {src}"
    facts, refs = [], {}
    unusable = [k for k in sample["features"] if specs[k].get("facts") is False]
    for feat in sample["features"]:
        f, ref = feature_facts(feat, specs[feat], sample["daily"][feat])
        if feat in unusable:  # reference values kept for inspection, no facts
            f, ref = [], ref | {"facts": False}
        facts += f
        refs[feat] = ref | {"unit": sample["units"][feat], "caveats": specs[feat]["caveats"]}

    order = {"must": 0, "should": 1, "optional": 2}
    facts.sort(key=lambda f: (order[f["salience"]], f["type"] == "stable", f["feature"]))
    for i, f in enumerate(facts, 1):
        f["id"] = f"F{i:02d}"
    facts = [{"id": f.pop("id"), **f} for f in facts]

    unavailable = [k for k, v in refs.items() if not v["available"] and k not in unusable]
    topic = lambda sp: sp.get("topic", sp["label"])
    other = sorted({topic(SPEC["features"][s][k]) for s in SPEC["features"] if s != src
                    for k in SPEC["features"][s]} - {topic(specs[k]) for k in specs})
    skip = set(other) | set(SPEC.get("never_measured_extra_exclude", {}).get(src, []))
    extra = [t for t in SPEC["never_measured_extra"] if t not in skip]
    used_caveats = sorted({c for v in refs.values() for c in v["caveats"]})
    return {
        "sample_id": sample["sample_id"],
        "source": src,
        "spec_version": SPEC["version"],
        "window": {"start": sample["window_start"], "end": sample["window_end"],
                   "baseline": "days 1-21", "recent": "days 22-28 (final week)",
                   "start_weekday": sample["window_start_weekday"]},
        "coverage": {"observed_days": sample["coverage"]["observed_days"],
                     "final_week_observed_days": sample["coverage"]["last_week_observed_days"]},
        "facts": facts,
        "salience_counts": {s: sum(f["salience"] == s for f in facts) for s in order},
        "reference_values": refs,
        "constraints": {
            "never_measured": other + extra,
            "unavailable_in_window": unavailable,
            "unusable_features": unusable,
            "no_verdict_features": [k for k, s in specs.items() if s.get("verdict_allowed") is False],
            "no_clinical_range_features": [k for k, s in specs.items()
                                           if not s.get("anchor") and k not in unusable],
            "rules": [x for x in SPEC["rules"] if unusable or x["id"] != "R6_unusable"],
        },
        "caveats": {c: SPEC["caveats"][c] for c in used_caveats},
    }


def render_md(fs):
    lines = [f"# Fact sheet {fs['sample_id']} ({fs['source']})",
             f"Window {fs['window']['start']} to {fs['window']['end']} (starts {fs['window']['start_weekday']}); "
             f"{fs['coverage']['observed_days']}/28 observed days, "
             f"{fs['coverage']['final_week_observed_days']}/7 in final week.", "",
             "| id | salience | type | statement | reliability |", "|---|---|---|---|---|"]
    for f in fs["facts"]:
        lines.append(f"| {f['id']} | {f['salience']} | {f['type']} | {f['statement']} | {f.get('reliability', '')} |")
    c = fs["constraints"]
    lines += ["", "**Constraints**",
              f"- Never measured here: {', '.join(c['never_measured'])}",
              f"- No data in window: {', '.join(c['unavailable_in_window']) or 'none'}",
              *([f"- Recorded but unusable (no facts; claims are unsupported): {', '.join(c['unusable_features'])}"]
                if c["unusable_features"] else []),
              f"- No normal/abnormal verdict: {', '.join(c['no_verdict_features']) or 'none'}",
              f"- No clinical range: {', '.join(c['no_clinical_range_features'])}",
              "- Descriptive only: no diagnosis, mental-health inference or PHQ-4 statement.",
              "", "**Caveats**"] + [f"- `{k}`: {v}" for k, v in fs["caveats"].items()]
    return "\n".join(lines) + "\n"


def render_sample_md(sample):
    """Day-by-day table of the original sample, for checking a fact sheet by eye."""
    specs = SPEC["features"][sample["source"]]
    start = np.datetime64(sample["window_start"])
    feats = sample["features"]
    lines = [f"# Sample {sample['sample_id']} ({sample['source']})",
             f"Window {sample['window_start']} to {sample['window_end']}; label on the last day: "
             f"PHQ-4 {sample['phq4_score']:.0f} ({sample['phq4_band']}, {sample['label_source']}). "
             "The label is NOT used by the fact sheet.", "",
             "| day | date | weekday | " + " | ".join(specs[f]["label"] for f in feats) + " |",
             "|---|---|---|" + "---|" * len(feats)]
    for d in range(28):
        date = start + np.timedelta64(d, "D")
        week_break = d in (7, 14, 21)
        if week_break:
            lines.append("| " + ("**final week**" if d == 21 else f"week {d // 7 + 1}") + " |" + " |" * (len(feats) + 2))
        vals = [fmt(sample["daily"][f][d], specs[f]["display"]) or "-" for f in feats]
        weekday = date.astype("datetime64[D]").item().strftime("%a")
        lines.append(f"| {d + 1} | {date} | {weekday} | " + " | ".join(vals) + " |")
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser()
    pick = ap.add_mutually_exclusive_group(required=True)
    pick.add_argument("--samples", nargs="+")
    pick.add_argument("--source", choices=sorted(SPEC["features"]), help="every sample of one source")
    ap.add_argument("--out", help="default: $MULTIWEEK_OUT/factsheets/trial, or v2/<source> with --source")
    a = ap.parse_args()
    data = {s["sample_id"]: s for s in json.loads((OUT / "multiweek_4wk.json").read_text())}
    out = Path(a.out or OUT / "factsheets" / (f"v2/{a.source}" if a.source else "trial"))
    out.mkdir(parents=True, exist_ok=True)
    for sid in a.samples or [k for k, v in data.items() if v["source"] == a.source]:
        sample = {k: v for k, v in data[sid].items() if k not in LABEL_FIELDS}  # label-blind
        fs = factsheet(sample)
        (out / f"{sid}.json").write_text(json.dumps(fs, indent=1, allow_nan=False))
        (out / f"{sid}.md").write_text(render_md(fs))
        # The original record, for inspection next to its fact sheet (contains the label).
        (out / f"{sid}.sample.json").write_text(json.dumps(data[sid], indent=1, allow_nan=False))
        (out / f"{sid}.sample.md").write_text(render_sample_md(data[sid]))
        print(f"{sid}: {fs['salience_counts']} -> {out / sid}.json/.md")


if __name__ == "__main__":
    main()
