# Multi-week dataset and fact sheets

The data side of the project. It has two parts:

1. `build.py` turns the raw GLOBEM, College Experience (CED), HRV and LifeSnaps files into
   the 4-week dataset `multiweek_4wk.json`.
2. `factsheet.py` produces a label-blind, deterministic fact sheet for each sample. These are
   the fact sheets the summarizer and reasoner modules in this repository use.

**No data is included.** Every output contains individual-level records. Keep outputs
local: `dataset/output/` and `data/` are git-ignored.

## Layout
| path | purpose |
|---|---|
| `build.py` | raw sources -> 28-day windows (`multiweek_4wk.json`, index CSV, build report) |
| `validate.py` | checks the built dataset against the contract below, re-reading labels from the raw files; exits non-zero on failure |
| `factsheet.py`, `factsheet_spec.yaml` | per-sample fact sheets (spec `factsheet.2`) |
| `catalog/clinical_ranges.yaml` | published clinical cut-offs used by the fact sheets (no cut-off is fitted to the data) |
| `phq4_similarity_mapping/` | Dhriti Krishnan's k-NN rule, which imputes the LifeSnaps label (see below) |

## Run
```bash
pip install -r dataset/requirements.txt
export CAPSTONE_DATA_ROOT=/path/to/raw/data   # default: <repo>/data
export MULTIWEEK_OUT=/path/to/private/output  # default: dataset/output
cd dataset
python3 build.py                              # -> $MULTIWEEK_OUT/multiweek_4wk.json, ...
python3 validate.py
python3 factsheet.py --source globem          # -> $MULTIWEEK_OUT/factsheets/v2/globem/
python3 factsheet.py --source ced             # likewise hrv, lifesnaps
python3 factsheet.py --samples <sample_id> …  # selected samples -> factsheets/trial/
```

The scripts need Python 3.9 or later.

### Expected raw-data layout under `$CAPSTONE_DATA_ROOT`
The datasets must be obtained from their providers under each one's data-use terms.
```
GLOBEM/physionet.org/files/globem/1.1/INS-W_{2,3,4}/{FeatureData,SurveyData}/...
CED_raw/Sensing/sensing.csv
CED_raw/EMA/general_ema.csv
HRV/data/{sleep_diary.csv, sensor_hrv_filtered.csv, survey.csv}
LifeSnaps/data/csv_rais_anonymized/daily_fitbit_sema_df_unprocessed.csv
LifeSnaps/data/scored_surveys/{stai.csv, panas.csv}
reference_injection/output/anchored_dataset.json               # upstream, see below
reference_injection/output/anchored_with_lifesnaps_phq4.json   # upstream, see below
```

### Upstream inputs for the LifeSnaps label
LifeSnaps has no PHQ-4. Its label comes from Dhriti Krishnan's k-NN rule, which needs two
labeled reference sets. Both are built by earlier stages of the project and are not
produced by this folder:
- `anchored_dataset.json`: weekly GLOBEM records with corrected PHQ-4 labels (the
  `source == "globem"` records are used, 247 weeks with complete sleep). This is the
  output of the team's weekly anchoring pipeline (`reference_injection/`).
- `anchored_with_lifesnaps_phq4.json`: the integrated anchor written by
  `phq4_similarity_mapping/similarity_pipeline.py`. Its CED records (sleep hours) are
  the CED reference. Its 40 LifeSnaps records are the rule's original labels, and
  `validate.py` reproduces all 40 of them before it checks the dataset.

GLOBEM, CED and HRV do not depend on these files. They are read only when building
LifeSnaps.

## Contents (as built 2026-11-16)
| source | samples | subjects | minimal / mild / moderate / severe | label |
|---|---:|---:|---|---|
| GLOBEM INS-W_2..4 | 1,037 | 521 | 532 / 327 / 121 / 57 | measured `phq4_EMA` |
| CED | 6,143 | 216 | 3,731 / 1,713 / 465 / 234 | measured `phq4_score` |
| HRV | 49 | 49 | 34 / 13 / 2 / 0 | derived from PHQ-9 and GAD-7 (M2b, below) |
| LifeSnaps | 49 | 31 | 0 / 34 / 15 / 0 | **imputed**: k-NN rule on last-week sleep (below) |
| **total** | **7,278** | **817** | 4,297 / 2,087 / 603 / 291 | |

GLOBEM INS-W_1 is left out because it has no PHQ-4.

## Sample definition
- 28 consecutive days ending on the label day; one PHQ-4 label from that last day.
- A day is observed when at least half the source's features are non-null. A window
  qualifies with >= 20/28 observed days and >= 5 of the last 7.
- No overlap: per subject, qualifying labels are taken oldest first and a label is kept
  only if its window starts after the previous kept window ends.
- HRV: the 28 diary days (2021-03-09 to 04-05) for each subject; label dated to the last
  diary day. Sensor HR/HRV indices are means of that UTC day's 5-minute epochs. The label
  is M2b: PHQ-9 and GAD-7 cut points mapped onto PHQ-2 + GAD-2
  (`build.phq4_from_phq9_gad7`).

## LifeSnaps label (imputed, not measured)
The rule (`phq4_similarity_mapping/`, by Dhriti Krishnan) is called unchanged through
`build.lifesnaps_imputer`:
- Label days are STAI/PANAS submission days. The 7 days ending on that day must have all
  of sleep duration, efficiency and WASO (minutesAsleep, sleep_efficiency, minutesAwake).
- The 7-day means are matched by k-NN (k = 5, robust-scaled, inverse-distance weights)
  against the GLOBEM reference weeks and, on sleep hours alone, against the CED reference
  weeks. The two estimates are averaged and rounded half up.
- `label_context.label_detail` holds the continuous and per-source estimates. It is not
  model input.

Consequences:
- **The label is a function of the window's own last-week sleep features**, so a model
  scoring above chance on LifeSnaps may be recovering the rule, not PHQ-4. Do not pool
  LifeSnaps with the measured-label sources.
- Averaging 10 neighbours pulls every estimate toward the reference mean, so labels fall in
  3-8 and LifeSnaps has no minimal or severe sample.

## Record fields
`sample_id` is `mw4_<source>_<subject_id>_<window end YYYYMMDD>`, stable across rebuilds.

`sample_id, source, subject_id, wave, window_start, window_end, label_date,
window_start_weekday, phq4_score, phq4_band, label_source, covid_era, features, units,
daily{feature: [28]}, weekly{feature: [4 x {mean, n_days}]}, coverage, label_context,
subject_n_samples, subject_weight`

- **`label_context` must not reach a model input.** It holds earlier PHQ-4 answers inside
  the window and HRV's PHQ-9/GAD-7 inputs. In earlier tests, previous-label persistence
  alone beat every sensing condition.
- `subject_weight = 1 / subject_n_samples`. CED is ~85% of samples (median ~30 per
  subject); weight by subject for any pooled metric or training mix.
- Units are native per source (GLOBEM and LifeSnaps sleep in min, CED and HRV in h); see
  `units`.
  - LifeSnaps activity (steps, sedentary, active) is nulled on non-wear days: no heart
    rate, or the whole day scored sedentary.
  - HRV sleep efficiency is emitted as percent to match GLOBEM; HRV latency is in minutes.
- `covid_era` uses the label date: pre < 2020-03-01 <= covid < 2021-01-01 <= post.

## Cleaning
- CED zero-fills dead sensors. Values are nulled when the sensor-quality columns show the
  sensor was not running (e.g. home time when `quality_loc == 0`, sleep when
  `quality_activity < 12`). Sleep is also nulled when it exceeds 14 h or the day has zero
  unlocks: sleep is inferred from phone inactivity, so an untouched phone reads as a 24 h
  night. Stress and social level are EMA self-report and left out.
- Hard bounds are applied per day; out-of-range values become null. Counts are in
  `build_report.json`.

## Caveats
- LifeSnaps: imputed labels in 3-8 only, from the window's own sleep (above); <= 2 windows
  per subject.
- HRV has no severe sample and only 49 windows; label provenance is derived, not measured.
- CED `calls_out` (12% fill) and `conversation_min` (26%) are platform-bound and mostly null.
- GLOBEM pids do not repeat across waves, so a person enrolled in two waves cannot be
  linked and is treated as two subjects.

## Fact sheets (reward-side only)
`factsheet.py` + `factsheet_spec.yaml` produce one label-blind fact sheet per sample. The
script removes `phq4_score`, `phq4_band`, `label_context` and `label_source` before
building it. A fact sheet holds:
- deviations of week 4 from the person's own weeks 1-3
- trends and variability changes
- clinical-range status, using published anchors from `catalog/clinical_ranges.yaml`
- data gaps
- constraints: quantities that were never measured, and features that get no verdict

Each fact carries a salience (`must` / `should` / `may`). No cohort statistics are used: a
fact may use only the person's own 28 days and published ranges. The spec's thresholds were
set a priori and never tuned against PHQ-4.

Next to each fact sheet, `factsheet.py` also writes `<sample_id>.sample.json/.md`. These are
the original records for inspection, and they **contain the PHQ-4 label**. Keep them out
of any policy input.

Spec `factsheet.2` notes:
- LifeSnaps:
  - Sleep duration, efficiency and resting HR reuse the catalog anchors.
  - WASO has no anchor (Fitbit minutes awake: most nights >= 41 min).
  - Sleep latency is 0 on ~99% of nights and is listed under `unusable_features`.
  - Steps, sedentary, active time, time in bed and all-day HR give change facts only.
  - RMSSD gets no verdict.
- CED `calls_out` uses min_effect `{abs: 1}`, so a 0 -> 0.3 calls/day change is not a
  deviation.
- Resting HR below 60 can become a "must" fact through the 4-day rule even though the
  catalog treats it as benign.
- LifeSnaps sleep duration, efficiency and WASO are the inputs of its imputed label, so
  any reward that relates summaries to the LifeSnaps label is circular.
