# Poster figures (Track A round 1, 2026-11-30)

| File | Content |
|---|---|
| `fig1_test_metrics` | Locked-test accuracy / macro-F1 / balanced accuracy for E0–E4 with participant-cluster bootstrap 95% CIs |
| `fig2_confusion_test` | Test confusion matrices, E1 (template → LR) vs E4 (Gemma 4 summary + facts → Qwen3-14B) |
| `fig3_validation_vs_test` | Macro-F1 validation → test per system (E4's validation gain over E3 did not replicate) |
| `fig4_summarizer` | Gemma 4 12B QLoRA SFT training loss + generation statistics |
| `fig5_grpo_pipeline` | Earlier Qwen3-4B SFT + GRPO results (different data slice: 480 balanced weekly GLOBEM windows; not comparable to Figs 1–4) |
| `fig6_summary_faithfulness_vs_prediction` | Summaries are faithful (team audit, GLOBEM + LifeSnaps; automated vs reviewed coverage shown) yet MUST+SHOULD-only facts reproduce the summary's accuracy loss on validation |

PNG at 300 dpi; SVG with editable text. `chart_data_aggregates.json` holds aggregate numbers only (no participant-level data), computed by the analysis scripts in `experiments/` from `runs/` (gitignored). Fig. 6 panel A comes from the team's `SFT_Summary_Generation_Results.docx` (GLOBEM, LifeSnaps reviewed values) and the raw Nova Pro judge files in `gemma4_lifesnaps_hrv_v6_complete.zip` (LifeSnaps automated values); panel B from validation runs (`docs/IMPLEMENTATION.md` R07). Fig. 5 values come from the GRPO handoff notes (`claude/session-handoff-2026-10-27.md` in the project): 8/69 → 13/69 correct, critical miss 17/19 → 16/19, MAE 1.39 → 1.12; classical baselines from `results/clean_baseline_results.json`.

Regenerate: `python reports/poster/make_charts.py reports/poster/chart_data_aggregates.json reports/poster`

Before publishing, confirm the GLOBEM (PhysioNet) data use agreement permits sharing aggregate results.
