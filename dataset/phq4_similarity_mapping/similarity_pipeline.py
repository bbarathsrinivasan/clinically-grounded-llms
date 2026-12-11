"""Impute LifeSnaps PHQ-4 from GLOBEM, optionally adding College Experience."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
from collections import Counter
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
from statistics import mean

from feature_config import CED_FEATURES, COLLEGE_FEATURES, GLOBEM_FEATURES
from features import weekly_vector
from matching import build_reference_index, match_one, plot_feature_space


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DEFAULT_ANCHOR = ROOT / "LifeSnaps/anchored_dataset_new.json"
DEFAULT_SCHEMA_ANCHOR = ROOT / "LifeSnaps/anchored_dataset_old.json"
DEFAULT_TRAIN = ROOT / "LifeSnaps/reprocessed_weekly/lifesnaps_weekly_stai_panas_train.json"
DEFAULT_TEST = ROOT / "LifeSnaps/reprocessed_weekly/lifesnaps_weekly_stai_panas_test.json"
DEFAULT_OUTPUT_DIR = HERE / "mapping_output"
SEED = "lifesnaps-globem-phq4-v1"
ALIAS_SPECS = {
    "sleep_duration": ("sleep_duration_min", 1 / 60),
    "in_bed_duration": ("in_bed_duration_hr", 1.0),
    "sleep_latency": ("sleep_latency_min", 1 / 60),
    "waso": ("wake_after_sleep_min", 1.0),
}
METADATA_SUFFIXES = (
    "__range", "__range_days", "__pctile", "__pctile_n", "__flag"
)


def load_records(path: Path) -> list[dict]:
    records = json.loads(path.read_text())
    if not isinstance(records, list) or not all(isinstance(row, dict) for row in records):
        raise ValueError(f"Expected a list of records in {path}")
    return records


def stable_hash(value: str) -> str:
    return hashlib.sha256(f"{SEED}:{value}".encode()).hexdigest()


def select_lifesnaps(records: list[dict], count: int) -> tuple[list[dict], int]:
    """Take one complete GLOBEM-space week per person before taking repeats."""
    eligible = [
        row for row in records
        if weekly_vector(row, GLOBEM_FEATURES, "lifesnaps") is not None
    ]
    by_participant: dict[str, list[dict]] = {}
    for row in eligible:
        participant = row.get("subject_id")
        if not participant or not row.get("sample_id"):
            raise ValueError("LifeSnaps records need sample_id and subject_id")
        by_participant.setdefault(str(participant), []).append(row)
    for weeks in by_participant.values():
        weeks.sort(key=lambda row: stable_hash(f"{row['subject_id']}:{row['sample_id']}"))
    participants = sorted(by_participant, key=stable_hash)

    selected = []
    depth = 0
    while len(selected) < count:
        added = False
        for participant in participants:
            weeks = by_participant[participant]
            if depth < len(weeks):
                selected.append(weeks[depth])
                added = True
                if len(selected) == count:
                    break
        if not added:
            raise ValueError(
                f"Only {len(eligible)} LifeSnaps weeks have complete GLOBEM "
                f"features; cannot select {count}"
            )
        depth += 1
    return selected, len(eligible)


def source_result(globem: dict, college: dict | None) -> dict:
    """Keep source estimates separate and average them when both exist."""
    if college is None:
        weights = {"globem": 1.0, "college": 0.0}
        estimate = globem["estimate"]
        sources = ["globem"]
    else:
        weights = {"globem": 0.5, "college": 0.5}
        estimate = (globem["estimate"] + college["estimate"]) / 2
        sources = ["globem", "college"]
    if not 0 <= estimate <= 12:
        raise ValueError(f"PHQ-4 estimate is outside the 0–12 scale: {estimate}")
    return {
        "phq4_score": int(Decimal(str(estimate)).quantize(Decimal("1"), rounding=ROUND_HALF_UP)),
        "phq4_continuous_estimate": float(estimate),
        "phq4_globem_estimate": globem["estimate"],
        "phq4_college_estimate": college["estimate"] if college else None,
        "phq4_source_weights": weights,
        "phq4_sources_used": sources,
        "phq4_neighbors": {
            "globem": globem["neighbors"],
            "college": college["neighbors"] if college else None,
        },
        "phq4_feature_means": {
            "globem": globem["feature_means"],
            "college": college["feature_means"] if college else None,
        },
        "phq4_nearest_distance": {
            "globem": globem["nearest_distance"],
            "college": college["nearest_distance"] if college else None,
        },
        "phq4_label_source": "imputed_from_" + "_and_".join(sources) + "_neighbors",
    }


def scale_measurement(value: object, factor: float) -> object:
    """Convert a D1-D7 measurement or two-endpoint range without changing nulls."""
    if factor == 1:
        return copy.deepcopy(value)
    if isinstance(value, dict):
        return {
            day: round(float(measurement) * factor, 4)
            if isinstance(measurement, (int, float)) and not isinstance(measurement, bool)
            else measurement
            for day, measurement in value.items()
        }
    if isinstance(value, list):
        return [
            round(float(measurement) * factor, 4)
            if isinstance(measurement, (int, float)) and not isinstance(measurement, bool)
            else measurement
            for measurement in value
        ]
    return None


def project_lifesnaps(
    row: dict, score: int, columns: list[str]
) -> dict:
    """Populate only old-anchor columns, including approved semantic aliases."""
    projected = {column: copy.deepcopy(row.get(column)) for column in columns}
    for target, (source, factor) in ALIAS_SPECS.items():
        if target not in projected or projected[target] is not None:
            continue
        projected[target] = scale_measurement(row.get(source), factor)
        for suffix in METADATA_SUFFIXES:
            target_metadata = target + suffix
            if target_metadata not in projected or projected[target_metadata] is not None:
                continue
            source_metadata = row.get(source + suffix)
            projected[target_metadata] = (
                scale_measurement(source_metadata, factor)
                if suffix == "__range"
                else copy.deepcopy(source_metadata)
            )
    projected["phq4_score"] = score
    return projected


def severity(score: float) -> str:
    if score <= 2:
        return "minimal"
    if score <= 5:
        return "mild"
    if score <= 8:
        return "moderate"
    return "severe"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--anchor", type=Path, default=DEFAULT_ANCHOR)
    parser.add_argument(
        "--schema-anchor", type=Path, default=DEFAULT_SCHEMA_ANCHOR,
        help="Dataset defining the columns for appended LifeSnaps records",
    )
    parser.add_argument("--train", type=Path, default=DEFAULT_TRAIN)
    parser.add_argument("--test", type=Path, default=DEFAULT_TEST)
    parser.add_argument(
        "--college-weekly", type=Path,
        help="Optional College Experience list of labeled D1-D7 weekly records",
    )
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--count", type=int, default=40)
    parser.add_argument("--k", type=int, default=5)
    return parser.parse_args()


def run(args: argparse.Namespace) -> dict:
    if args.count < 1 or args.k < 1:
        raise ValueError("--count and --k must be positive")
    anchor = load_records(args.anchor)
    embedded_lifesnaps = [
        row for row in anchor
        if str(row.get("source", "")).lower() == "lifesnaps"
    ]
    reference_anchor = [
        row for row in anchor
        if str(row.get("source", "")).lower() != "lifesnaps"
    ]
    schema_anchor = load_records(args.schema_anchor)
    columns = sorted(set().union(*(row.keys() for row in schema_anchor)))
    if "phq4_score" not in columns:
        raise ValueError("Schema anchor must contain phq4_score")
    lifesnaps = load_records(args.train) + load_records(args.test)
    anchor_ids = [row.get("sample_id") for row in anchor]
    reference_ids = [row.get("sample_id") for row in reference_anchor + lifesnaps]
    if any(not sample_id for sample_id in anchor_ids + reference_ids):
        raise ValueError("Anchor and candidate sample IDs must be present")
    if len(anchor_ids) != len(set(anchor_ids)):
        raise ValueError("Anchor sample IDs must be unique")
    if len(reference_ids) != len(set(reference_ids)):
        raise ValueError("Non-LifeSnaps anchor and candidate IDs must be unique")
    if any("phq4_score" in row for row in lifesnaps):
        raise ValueError("LifeSnaps input already contains PHQ-4 values")

    globem_records = [
        row for row in reference_anchor if str(row.get("source", "")).lower() == "globem"
    ]
    globem_index = build_reference_index("GLOBEM", globem_records, GLOBEM_FEATURES, args.k)
    selected, eligible_count = select_lifesnaps(lifesnaps, args.count)
    embedded_by_id = {row["sample_id"]: row for row in embedded_lifesnaps}
    if embedded_lifesnaps and (
        len(embedded_by_id) != len(embedded_lifesnaps)
        or set(embedded_by_id) != {row["sample_id"] for row in selected}
    ):
        raise ValueError(
            "Embedded LifeSnaps IDs differ from the selected candidate weeks; "
            "cannot safely replace their PHQ-4 estimates"
        )

    college_index = None
    college_input_count = None
    college_features = None
    if args.college_weekly is not None:
        college_records = load_records(args.college_weekly)
        source_names = {
            str(row.get("source", "")).lower() for row in college_records
        }
        college_names = {"ced", "college", "college_experience"}
        if source_names & college_names:
            college_records = [
                row for row in college_records
                if str(row.get("source", "")).lower() in college_names
            ]
        elif source_names != {""}:
            raise ValueError("The supplied College file has no College Experience records")
        college_input_count = len(college_records)
        college_features = (
            CED_FEATURES
            if any(isinstance(row.get("sleep_duration"), dict) for row in college_records)
            else COLLEGE_FEATURES
        )
        college_index = build_reference_index(
            "College Experience", college_records, college_features, args.k
        )

    matches = []
    for row in selected:
        globem = match_one(globem_index, row)
        if globem is None:
            raise AssertionError("Selected LifeSnaps week lost GLOBEM feature coverage")
        college = match_one(college_index, row) if college_index else None
        matches.append(
            {
                "sample_id": row["sample_id"],
                "subject_id": row["subject_id"],
                "original_split": row.get("split"),
                **source_result(globem, college),
            }
        )

    # Integrated anchors may already contain these LifeSnaps rows. In that
    # case preserve their fields and order, changing only the imputed score.
    if embedded_lifesnaps:
        estimate_by_id = {match["sample_id"]: match["phq4_score"] for match in matches}
        combined = []
        for row in anchor:
            if str(row.get("source", "")).lower() == "lifesnaps":
                updated = copy.deepcopy(row)
                updated["phq4_score"] = estimate_by_id[row["sample_id"]]
                combined.append(updated)
            else:
                combined.append(row)
        for match in matches:
            match["previous_phq4_score"] = embedded_by_id[match["sample_id"]]["phq4_score"]
    else:
        combined = list(anchor)
        for row, match in zip(selected, matches):
            combined.append(project_lifesnaps(row, match["phq4_score"], columns))

    args.output_dir.mkdir(parents=True, exist_ok=True)
    combined_path = args.output_dir / "anchored_with_lifesnaps_phq4.json"
    if combined_path.resolve() == args.anchor.resolve():
        raise ValueError("Output must not overwrite the anchored input")
    matches_path = args.output_dir / "lifesnaps_matches.json"
    summary_path = args.output_dir / "run_summary.json"
    globem_plot = args.output_dir / "feature_space_globem.png"
    college_plot = args.output_dir / "feature_space_college.png"
    globem_variance = plot_feature_space(globem_index, selected, globem_plot)
    college_variance = (
        plot_feature_space(college_index, selected, college_plot) if college_index else None
    )
    comparison = None
    if embedded_lifesnaps:
        changes = [
            match["phq4_score"] - match["previous_phq4_score"]
            for match in matches
        ]
        comparison = {
            "previous_mean": mean(match["previous_phq4_score"] for match in matches),
            "new_mean": mean(match["phq4_score"] for match in matches),
            "mean_signed_change": mean(changes),
            "mean_absolute_change": mean(abs(change) for change in changes),
            "max_absolute_change": max(abs(change) for change in changes),
            "increased": sum(change > 1e-9 for change in changes),
            "decreased": sum(change < -1e-9 for change in changes),
            "severity_category_changes": sum(
                severity(match["phq4_score"])
                != severity(match["previous_phq4_score"])
                for match in matches
            ),
        }
    summary = {
        "anchor_path": str(args.anchor.resolve()),
        "schema_anchor_path": str(args.schema_anchor.resolve()),
        "lifesnaps_output_columns": len(columns),
        "lifesnaps_aliases": {
            target: {"source": source, "scale": factor}
            for target, (source, factor) in ALIAS_SPECS.items()
        },
        "anchor_records": len(anchor),
        "embedded_lifesnaps_records": len(embedded_lifesnaps),
        "lifesnaps_candidates": len(lifesnaps),
        "lifesnaps_complete_globem_candidates": eligible_count,
        "lifesnaps_selected": len(selected),
        "selected_participants": len({row["subject_id"] for row in selected}),
        "selected_original_splits": dict(Counter(row.get("split") for row in selected)),
        "globem_input_records": len(globem_records),
        "globem_complete_reference": len(globem_index.records),
        "college_input_records": college_input_count,
        "college_complete_reference": len(college_index.records) if college_index else None,
        "college_matched_selected": sum(
            match["phq4_college_estimate"] is not None for match in matches
        ),
        "k": args.k,
        "globem_features": [spec.name for spec in GLOBEM_FEATURES],
        "college_features": [spec.name for spec in college_features] if college_index else None,
        "aggregation": "mean of all seven observed days for every matching feature",
        "selection": "one week per eligible participant, then round-robin; SHA-256 seed",
        "selection_seed": SEED,
        "source_combination": "equal average when both available; GLOBEM otherwise",
        "score_rounding": "final continuous estimate rounded to nearest integer, halves up; source estimates retained unrounded in matches",
        "globem_pca_variance_explained": globem_variance,
        "college_pca_variance_explained": college_variance,
        "comparison_to_embedded_lifesnaps": comparison,
        "output_records": len(combined),
    }
    combined_path.write_text(json.dumps(combined, indent=2, allow_nan=False) + "\n")
    matches_path.write_text(json.dumps(matches, indent=2, allow_nan=False) + "\n")
    summary_path.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    return summary


def main() -> None:
    print(json.dumps(run(parse_args()), indent=2))


if __name__ == "__main__":
    main()
