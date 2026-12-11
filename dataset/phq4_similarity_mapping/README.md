# LifeSnaps PHQ-4 similarity mapping

Author: Dhriti Krishnan. The code is included unchanged. `../build.py` imports its
functions (`build_reference_index`, `match_one`, `source_result`) to impute the LifeSnaps
label, so it does not run this pipeline. The default paths and run commands below refer
to the original project layout, not this repository. Pass `--anchor`, `--train`,
`--test` and `--output-dir` explicitly to run it here.

This experiment assigns PHQ-4 proxy scores to 40 LifeSnaps participant-weeks
by matching them to labeled reference weeks. GLOBEM is required and is read
from `LifeSnaps/anchored_dataset_new.json` (`source == "globem"`) by default.
College Experience is optional. It can be supplied as a standalone weekly
export or inside an integrated anchor such as `Dataset/anchored_phq4.json`.
The input files are never changed.

## Run

From the capstone root, run with GLOBEM only:

```bash
python LifeSnaps/phq4_similarity_mapping/similarity_pipeline.py
```

To also use College Experience:

```bash
python LifeSnaps/phq4_similarity_mapping/similarity_pipeline.py \
  --anchor Dataset/anchored_phq4.json \
  --college-weekly Dataset/anchored_phq4.json \
  --output-dir LifeSnaps/phq4_similarity_mapping/mapping_output_with_college
```

Optional `--k` (default 5) and `--count` (default 40) control the neighbor
count and selected LifeSnaps weeks. `--anchor`, `--train`, and `--test` can
override the input paths. `--schema-anchor` defaults to
`LifeSnaps/anchored_dataset_old.json` and defines the columns appended
LifeSnaps records may contain. The older `match_globem_only.py` entry point
calls this same pipeline for compatibility.

## Inputs and selection

The LifeSnaps train and test exports are pooled as candidates; their existing
split labels are preserved for provenance and do not determine the experiment's
selection. A week must contain numeric D1-D7 values for all three GLOBEM
matching features: `sleep_duration_min`, `sleep_efficiency`, and
`wake_after_sleep_min`. The script chooses one eligible week per participant
before taking additional weeks in a round-robin pass. A fixed hash seed makes
the selection reproducible.

The same complete-seven-day rule applies to GLOBEM reference weeks. In the
integrated anchor, College Experience records have `source == "ced"`. Their
only directly comparable feature with the current LifeSnaps weekly export is
sleep duration: CED `sleep_duration` is in hours and LifeSnaps
`sleep_duration_min` is divided by 60. CED's walking, phone, home-time, stress,
and social fields are not mapped to different LifeSnaps measures. A separate
canonical College weekly export using `sleep_duration_min`, `steps`,
`active_min`, and `sedentary_min` remains supported. On LifeSnaps, that
`active_min` is the daily sum of its three activity-intensity fields.

College matching is skipped for an individual LifeSnaps week if the required
daily inputs are missing; GLOBEM matching still runs. If a College file is
explicitly supplied but has too few complete labeled weeks, the run fails
with an error. An integrated anchor that already contains the same selected
LifeSnaps weeks is supported: only those weeks' imputed `phq4_score` changes
in the new output, and their previous scores are recorded in the matches file.

## Matching and output

Each feature is summarized by its seven-day mean. Each reference source gets
its own robust scaler and k-nearest-neighbor index. Neighbors are selected by
Euclidean distance in that source's full scaled feature space. Their observed
PHQ-4 scores are combined with inverse-distance weights. When both sources
yield an estimate, their equal average is used. Otherwise the GLOBEM estimate
is used. The final `phq4_score` is rounded to the nearest integer (halves up)
on the 0–12 PHQ-4 scale. Unrounded source and combined estimates remain in
`lifesnaps_matches.json`. Distances are never compared across sources.

The default output directory is `mapping_output/`:

- `anchored_with_lifesnaps_phq4.json`: the 598 records from the current anchor
  copied without field changes, followed by selected LifeSnaps records using
  exactly the 128 columns from the old anchor schema. Old-schema fields that
  LifeSnaps lacks are `null`; LifeSnaps-only fields are omitted. LifeSnaps
  `hrs` and `risk_category` remain `null`.
- `lifesnaps_matches.json`: selected IDs, source estimates, nearest neighbors,
  distances, weights, and weekly feature means.
- `feature_space_globem.png`: PCA view of the GLOBEM and LifeSnaps feature space.
- `feature_space_college.png`: a one-dimensional sleep-duration plot for the
  integrated CED records, or a PCA view for a multi-feature College export.
- `run_summary.json`: input and matching counts, parameters, and provenance.

The plots are visual checks only; matching uses every feature in the source's
scaled space. LifeSnaps PHQ-4 values are experimental imputations. Their
neighbor provenance and source estimates are in `lifesnaps_matches.json`.
When an integrated anchor already has LifeSnaps scores, the summary also
reports their changes after adding College Experience.

## LifeSnaps fields projected into the old anchor schema

Fields with identical names are copied directly. The estimated `phq4_score`
is the rounded nearest-neighbor estimate. These four additional fields
are mapped by meaning, day by day:

| Old-anchor field | LifeSnaps field | Conversion |
| --- | --- | --- |
| `sleep_duration` | `sleep_duration_min` | Minutes divided by 60 to hours |
| `in_bed_duration` | `in_bed_duration_hr` | Direct copy in hours |
| `sleep_latency` | `sleep_latency_min` | Minutes divided by 60 to hours; the anchor unit is inferred from its values |
| `waso` | `wake_after_sleep_min` | Direct copy in minutes as the closest matching awake-time measure |

Matching `__pctile`, `__pctile_n`, `__range_days`, and `__flag` metadata are
copied for each alias where present. `__range` endpoints are converted when
the measurement unit changes. Missing metadata remains `null`.

## Code structure

- `feature_config.py`: source-specific field mappings.
- `features.py`: complete-week feature extraction.
- `matching.py`: reference scaling, nearest-neighbor estimates, PCA plots.
- `similarity_pipeline.py`: input loading, participant-aware selection, source
  combination, and export.
