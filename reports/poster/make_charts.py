"""Poster charts for Track A round 1 + earlier GRPO pipeline. Aggregates only (no participant data).
Input: chart_data_aggregates.json (computed on the data-holding machine). Output: PNG (300 dpi) + SVG."""
import json, sys
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

SRC = Path(sys.argv[1]); OUT = Path(sys.argv[2]); OUT.mkdir(parents=True, exist_ok=True)
D = json.loads(SRC.read_text())

# Palette (validated: blue/orange/aqua pass CVD + normal-vision; orange/aqua <3:1 -> direct labels everywhere)
TEXT, TEXT2, GRID, SURF = '#191919', '#666666', '#e6e6e6', '#ffffff'
BASE, CLASSICAL, LLM = '#9c9c9c', '#257de0', '#f47230'
SEQ = ['#ffffff', '#cce3fd', '#9dc8f7', '#6aabf1', '#338ced', '#2370cd', '#1757ac', '#0e3d7e']
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 11, 'text.color': TEXT, 'axes.labelcolor': TEXT2,
                     'xtick.color': TEXT2, 'ytick.color': TEXT2, 'axes.edgecolor': GRID, 'axes.linewidth': 1,
                     'figure.facecolor': SURF, 'axes.facecolor': SURF, 'svg.fonttype': 'none'})

def clean(ax, grid_axis='x'):
    for s in ('top', 'right', 'left'): ax.spines[s].set_visible(False)
    ax.spines['bottom'].set_color(GRID)
    ax.grid(axis=grid_axis, color=GRID, linewidth=1, linestyle='-'); ax.set_axisbelow(True)
    ax.tick_params(length=0)

def save(fig, name):
    fig.savefig(OUT / f'{name}.png', dpi=300, bbox_inches='tight'); fig.savefig(OUT / f'{name}.svg', bbox_inches='tight'); plt.close(fig)

SYS = [('E0', 'E0  Always "minimal"', BASE), ('E1', 'E1  Fact template → LR', CLASSICAL),
       ('E2', 'E2  Gemma 4 summary → LR', CLASSICAL), ('E3', 'E3  Fact template → Qwen3-14B', LLM),
       ('E4', 'E4  Gemma 4 summary + facts → Qwen3-14B', LLM)]
T = D['test']; tt = D['test_truth']; n_test = sum(tt.values())

# ---------- Fig 1: test metrics with participant-cluster 95% CIs (small multiples, one shared scale) ----------
fig, axes = plt.subplots(1, 3, figsize=(13, 3.9), sharey=True)
metrics = [('accuracy', 'Accuracy'), ('macro_f1', 'Macro-F1'), ('balanced_accuracy', 'Balanced accuracy')]
ypos = np.arange(len(SYS))[::-1]
for ax, (key, title) in zip(axes, metrics):
    ref = T['E0'][key]
    ax.axvline(ref, color=BASE, linewidth=1.5, zorder=1)
    for (k, label, col), y in zip(SYS, ypos):
        v = T[k][key]; lo, hi = T[k][key + '_ci']
        ax.plot([lo, hi], [y, y], color=col, linewidth=2, solid_capstyle='round', zorder=2)
        ax.plot(v, y, 'o', markersize=9, color=col, markeredgecolor=SURF, markeredgewidth=2, zorder=3)
        ax.text(hi + 0.012, y, f'{v:.3f}', va='center', fontsize=10, color=TEXT)
    ax.set_title(title, loc='left', fontsize=12, fontweight='bold', color=TEXT)
    ax.set_xlim(0, 0.75 if key == 'accuracy' else 0.45)
    clean(ax)
axes[0].set_yticks(ypos); axes[0].set_yticklabels([s[1] for s in SYS], fontsize=10.5, color=TEXT)
handles = [plt.Line2D([], [], marker='o', linestyle='', markersize=9, color=c, label=l)
           for l, c in [('Baseline', BASE), ('Classical (logistic regression)', CLASSICAL), ('LLM reasoner (zero-shot)', LLM)]]
fig.legend(handles=handles, loc='upper left', bbox_to_anchor=(0.0, 1.07), ncol=3, frameon=False, fontsize=10.5)
fig.suptitle(f'Locked test (n = {n_test} windows, {D["test_participants"]} participants): the classical baseline is best',
             x=0.0, y=1.16, ha='left', fontsize=14, fontweight='bold')
fig.text(0.0, -0.06, 'Dots: point estimate. Lines: 95% CI from participant-cluster bootstrap (4,000 resamples). '
         'Gray rule: always-"minimal" baseline. Severe windows caught: 0/5 for every system.', fontsize=9.5, color=TEXT2)
fig.tight_layout(); save(fig, 'fig1_test_metrics')

# ---------- Fig 2: confusion matrices E1 vs E4 (test) ----------
fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6))
rows = ['Minimal', 'Mild', 'Moderate', 'Severe']; cols = ['Minimal', 'Mild', 'Moderate', 'Severe', 'Invalid']
for ax, (k, title) in zip(axes, [('E1', 'E1  Fact template → logistic regression'), ('E4', 'E4  Gemma 4 summary + facts → Qwen3-14B')]):
    cm = np.array(T[k]['confusion']); share = cm / cm.sum(axis=1, keepdims=True)
    idx = np.clip((share * (len(SEQ) - 1)).round().astype(int), 0, len(SEQ) - 1)
    for i in range(4):
        for j in range(5):
            ax.add_patch(plt.Rectangle((j, 3 - i), 1, 1, facecolor=SEQ[idx[i, j]], edgecolor=SURF, linewidth=2))
            dark = idx[i, j] >= 4
            ax.text(j + 0.5, 3 - i + 0.5, str(cm[i, j]), ha='center', va='center', fontsize=12,
                    color='#ffffff' if dark else (TEXT if cm[i, j] else '#b5b5b5'), fontweight='bold' if cm[i, j] else 'normal')
    ax.add_patch(plt.Rectangle((2, 0), 2, 4, fill=False, edgecolor=TEXT, linewidth=1.5, linestyle='-'))
    ax.set_xlim(0, 5); ax.set_ylim(0, 4); ax.set_aspect('equal')
    ax.set_xticks(np.arange(5) + 0.5); ax.set_xticklabels(cols, fontsize=10); ax.xaxis.tick_top()
    ax.set_yticks(np.arange(4) + 0.5); ax.set_yticklabels(rows[::-1], fontsize=10)
    for s in ax.spines.values(): s.set_visible(False)
    ax.tick_params(length=0)
    ax.xaxis.set_label_position('top'); ax.set_xlabel('Predicted band', fontsize=10, color=TEXT2, labelpad=6); ax.set_ylabel('True PHQ-4 band', fontsize=10, color=TEXT2)
    ax.set_title(title, fontsize=11.5, fontweight='bold', color=TEXT, pad=40, loc='left')
fig.suptitle('Neither system ever predicts moderate or severe (outlined columns are empty)', x=0.02, y=1.04, ha='left',
             fontsize=14, fontweight='bold')
fig.text(0.02, -0.04, f'Locked test, n = {n_test}. Cell numbers are window counts; shading is the share of each true band (row). '
         '"Invalid" = output broke the response contract and was scored as an error.', fontsize=9.5, color=TEXT2)
fig.tight_layout(); save(fig, 'fig2_confusion_test')

# ---------- Fig 3: validation -> test macro-F1 (replication) ----------
V = D['validation']
fig, ax = plt.subplots(figsize=(7.2, 4.8))
label_y = {}
for k, label, col in SYS:
    a, b = V[k]['macro_f1'], T[k]['macro_f1']
    ax.plot([0, 1], [a, b], color=col, linewidth=2, solid_capstyle='round', zorder=2)
    ax.plot([0, 1], [a, b], 'o', markersize=9, color=col, markeredgecolor=SURF, markeredgewidth=2, zorder=3)
    label_y[k] = (a, b, label, col)
# direct labels at right end, nudged apart to avoid collisions
ends = sorted(label_y.items(), key=lambda kv: kv[1][1])
placed = []
for k, (a, b, label, col) in ends:
    y = max(b, placed[-1] + 0.0105) if placed else b
    placed.append(y)
    if abs(y - b) > 1e-9: ax.plot([1.015, 1.045], [b, y], color=TEXT2, linewidth=0.8)
    ax.text(1.05, y, f'{label}  {b:.3f}', va='center', fontsize=9.5, color=TEXT)
for k, (a, b, label, col) in label_y.items():
    ax.text(-0.05, a, f'{a:.3f}', va='center', ha='right', fontsize=9.5, color=TEXT)
ax.set_xlim(-0.25, 1.0); ax.set_xticks([0, 1]); ax.set_xticklabels(['Validation\n(n = 104)', 'Locked test\n(n = 111)'], fontsize=10.5, color=TEXT)
ax.set_ylim(0.14, 0.33); ax.set_ylabel('Macro-F1')
clean(ax, 'y'); ax.spines['bottom'].set_visible(False)
ax.set_title('Ranking held, except E4: its validation gain over E3 did not replicate', loc='left', fontsize=12.5, fontweight='bold', pad=12)
fig.text(0.0, -0.04, 'E3/E4 use the forced-choice protocol, frozen before test. Point estimates only; see Fig. 1 for intervals.',
         fontsize=9, color=TEXT2)
fig.tight_layout(); save(fig, 'fig3_validation_vs_test')

# ---------- Fig 4: summarizer (Gemma 4 12B QLoRA SFT) ----------
G = D['generation']; M = D['sft_meta']; loss = np.array(D['sft_loss'])
fig = plt.figure(figsize=(12.5, 4.2)); gs = fig.add_gridspec(1, 2, width_ratios=[1.35, 1])
ax = fig.add_subplot(gs[0])
ax.plot(loss[:, 0], loss[:, 1], color=CLASSICAL, linewidth=2, solid_capstyle='round')
ax.axvline(103, color=GRID, linewidth=1.5); ax.text(105, loss[:, 1].max() * 0.92, 'epoch 2', fontsize=9.5, color=TEXT2)
ax.text(loss[0, 0] + 3, loss[0, 1], f'{loss[0, 1]:.2f}', fontsize=9.5, va='center', color=TEXT)
ax.text(loss[-1, 0], loss[-1, 1] + 0.09, f'{loss[-1, 1]:.2f}', fontsize=9.5, ha='center', color=TEXT)
ax.set_xlabel('Optimizer step'); ax.set_ylabel('Training loss (completion tokens)')
ax.set_ylim(0, loss[:, 1].max() * 1.08); clean(ax, 'y')
ax.set_title('Summarizer SFT: Gemma 4 12B-it + QLoRA (r = 16), 822 windows, 2 epochs', loc='left', fontsize=11.5, fontweight='bold')
ax2 = fig.add_subplot(gs[1]); ax2.axis('off')
tot = sum(G[s]['n'] for s in G); med_in = np.median([G[s]['input_tokens'][2] for s in G]); med_out = np.median([G[s]['generated_tokens'][2] for s in G])
med_words = np.median([G[s]['summary_words'][2] for s in G]); med_sec = np.median([G[s]['seconds'][2] for s in G])
tiles = [(f'{med_in/1000:.1f}k → {med_out:.0f}', 'median input → output tokens per 28-day window'),
         (f'~{med_in/med_out:.0f}×', 'compression (median ~%d-word summary)' % med_words),
         (f'{tot:,}/{tot:,}', 'summaries generated successfully (train/val/test)'),
         (f'{med_sec:.0f} s', 'median generation time per summary (greedy, NF4)')]
for i, (big, small) in enumerate(tiles):
    y = 0.92 - i * 0.25
    ax2.text(0.02, y, big, fontsize=20, fontweight='bold', color=TEXT, va='top', transform=ax2.transAxes)
    ax2.text(0.02, y - 0.12, small, fontsize=10, color=TEXT2, va='top', transform=ax2.transAxes)
fig.text(0.0, -0.05, f'Logged every 5 steps; the spike at step 55 is in the training log. No validation loss was logged. Loss fell from {loss[0,1]:.2f} to {loss[-1,1]:.2f} '
         f'(mean {M["train_loss"]:.2f}).\nLow training loss does not show the summaries are useful downstream: see Fig. 1 (E2 vs E1, E4 vs E3).',
         fontsize=9.5, color=TEXT2)
fig.tight_layout(); save(fig, 'fig4_summarizer')

# ---------- Fig 5: earlier GRPO pipeline (different data slice; not comparable to Figs 1-4) ----------
fig, axes = plt.subplots(1, 3, figsize=(13, 3.9), gridspec_kw={'width_ratios': [1.6, 1, 1]})
ax = axes[0]
bars = [('Majority class', 24.9, BASE), ('XGBoost', 24.9, CLASSICAL), ('Logistic regression', 27.4, CLASSICAL),
        ('Qwen3-4B SFT only', 100 * 8 / 69, LLM), ('Qwen3-4B SFT + GRPO', 100 * 13 / 69, LLM)]
yb = np.arange(len(bars))[::-1]
for (lab, v, c), y in zip(bars, yb):
    ax.barh(y, v, height=0.55, color=c, edgecolor=SURF, linewidth=2)
    ax.text(v + 0.6, y, f'{v:.1f}%', va='center', fontsize=10, color=TEXT)
ax.axvline(25, color=TEXT2, linewidth=1.2); ax.text(25.4, yb[0] + 0.45, 'chance (4 balanced classes)', fontsize=9, color=TEXT2)
ax.set_yticks(yb); ax.set_yticklabels([b[0] for b in bars], fontsize=10.5, color=TEXT); ax.set_xlim(0, 34)
ax.set_xlabel('Exact-match accuracy'); clean(ax); ax.set_title('Accuracy', loc='left', fontsize=12, fontweight='bold')
def dumbbell(ax, title, a, b, fmt, xlim, xlabel, note):
    ax.plot([a, b], [0, 0], color=LLM, linewidth=2, solid_capstyle='round')
    ax.plot(a, 0, 'o', markersize=10, color=SURF, markeredgecolor=LLM, markeredgewidth=2.5)
    ax.plot(b, 0, 'o', markersize=10, color=LLM, markeredgecolor=SURF, markeredgewidth=2)
    ax.text(a, 0.16, f'SFT only\n{fmt(a)}', ha='center', fontsize=9.5, color=TEXT)
    ax.text(b, -0.3, f'+ GRPO\n{fmt(b)}', ha='center', fontsize=9.5, color=TEXT)
    ax.set_xlim(*xlim); ax.set_ylim(-0.5, 0.5); ax.set_yticks([]); ax.set_xlabel(xlabel)
    clean(ax); ax.set_title(title, loc='left', fontsize=12, fontweight='bold')
    ax.text(0, -0.62, note, transform=ax.get_xaxis_transform(), fontsize=9, color=TEXT2)
dumbbell(axes[1], 'Severe → minimal/mild misses', 100 * 17 / 19, 100 * 16 / 19, lambda v: f'{v:.1f}%  ({round(v*19/100)}/19)',
         (75, 95), 'Critical miss rate (lower is better)', '')
dumbbell(axes[2], 'Ordinal error', 1.39, 1.12, lambda v: f'{v:.2f}', (0.9, 1.6), 'MAE in bands (lower is better)', '')
fig.suptitle('Earlier approach: Qwen3-4B with SFT + GRPO (safety-shaped reward) improved but stayed below the classical floor',
             x=0.0, y=1.07, ha='left', fontsize=13.5, fontweight='bold')
fig.text(0.0, -0.1, 'Different data slice from Figs. 1–4: 480 class-balanced weekly GLOBEM windows (tier 1). LLM: held-out-subject evaluation, '
         'n = 69 (19 severe), 40 GRPO steps, one run.\nClassical baselines: subject-grouped cross-validation on all 480 rows (logistic regression severe recall 0.35). '
         'Not directly comparable to the 28-day PHQ-4 results.', fontsize=9.2, color=TEXT2)
fig.tight_layout(); save(fig, 'fig5_grpo_pipeline')

# ---------- Fig 6: summaries are faithful, but the importance filter drops predictive facts ----------
# Sources: GLOBEM audit = team report SFT_Summary_Generation_Results.docx (57-window test subset; per-window files not shared).
# LifeSnaps automated = raw Nova Pro files in gemma4_lifesnaps_hrv_v6_complete.zip (re-derived); reviewed = team report.
# Panel B = validation.json for ml_template (all), ml_template_priority (MUST+SHOULD), ml_sft (summary). docs/IMPLEMENTATION.md R07.
FA = [('GLOBEM', 'No factual errors', 57, 57, None), ('GLOBEM', 'No unsupported claims', 57, 57, None),
      ('GLOBEM', 'MUST facts covered', 49, 49, None),
      ('LifeSnaps', 'No factual errors', 49, 49, None), ('LifeSnaps', 'No unsupported claims', 49, 49, None),
      ('LifeSnaps', 'MUST facts covered', 51, 59, 57), ('LifeSnaps', 'SHOULD facts covered', 124, 130, 128),
      ('LifeSnaps', 'OPTIONAL facts kept', 8, 564, None)]
PRI = D['validation_priority']
fig, (axa, axb) = plt.subplots(1, 2, figsize=(13.5, 4.8), gridspec_kw={'width_ratios': [1.25, 1]})
yy = np.arange(len(FA))[::-1].astype(float); yy[:3] += 0.5   # small gap between datasets
for (ds, lab, k, n, rev), y in zip(FA, yy):
    opt = lab.startswith('OPTIONAL'); col = LLM if opt else CLASSICAL; v = 100 * k / n
    axa.plot([0, v], [y, y], color=col, linewidth=2, solid_capstyle='round', alpha=0.35)
    axa.plot(v, y, 'o', markersize=10, color=SURF if rev else col, markeredgecolor=col, markeredgewidth=2.2, zorder=3)
    txt = f'{k}/{n} ({v:.0f}%)' if v < 99.95 else f'{k}/{n}'
    if rev:
        vr = 100 * rev / n
        axa.plot(vr, y, 'o', markersize=10, color=col, markeredgecolor=SURF, markeredgewidth=2, zorder=4)
        txt = f'automated {k}/{n} → reviewed {rev}/{n}'
        axa.text(101.5, y, txt, va='center', fontsize=9.5, color=TEXT)
    else:
        axa.text(v + (3 if opt else 2.6), y, txt, va='center', fontsize=9.5, color=TEXT)
axa.set_yticks(yy); axa.set_yticklabels([f'{ds} · {lab}' for ds, lab, *_ in FA], fontsize=10, color=TEXT)
axa.set_xlim(0, 104); axa.set_xticks([0, 25, 50, 75, 100]); axa.set_xticklabels(['0%', '25%', '50%', '75%', '100%'])
clean(axa); axa.set_title('A  Faithful to the fact sheet, but selective', loc='left', fontsize=12, fontweight='bold')
axa.legend(handles=[plt.Line2D([], [], marker='o', ls='', ms=9, color=CLASSICAL, label='pass / covered (team report after review)'),
                    plt.Line2D([], [], marker='o', ls='', ms=9, color=SURF, markeredgecolor=CLASSICAL, markeredgewidth=2, label='automated judge (before manual review)'),
                    plt.Line2D([], [], marker='o', ls='', ms=9, color=LLM, label='share of OPTIONAL facts retained')],
           loc='lower left', bbox_to_anchor=(-0.45, -0.25), ncol=3, frameon=False, fontsize=9.2)
bars = [('All facts (median 14)\nE1 template', V['E1']['macro_f1']), ('MUST + SHOULD facts only\n(median 3–4)', PRI['macro_f1']),
        ('Gemma 4 summary\nE2', V['E2']['macro_f1'])]
yb = np.arange(len(bars))[::-1]
for (lab, v), y in zip(bars, yb):
    axb.barh(y, v, height=0.55, color=CLASSICAL, edgecolor=SURF, linewidth=2)
    axb.text(v + 0.004, y, f'{v:.3f}', va='center', fontsize=10.5, color=TEXT, fontweight='bold')
axb.axvline(V['E0']['macro_f1'], color=BASE, linewidth=1.5)
axb.text(V['E0']['macro_f1'] + 0.003, yb[-1] - 0.48, 'always "minimal" (0.162)', fontsize=9, color=TEXT2)
axb.set_yticks(yb); axb.set_yticklabels([b[0] for b in bars], fontsize=10, color=TEXT); axb.set_ylim(yb[-1] - 0.65, yb[0] + 0.5)
axb.set_xlim(0, 0.33); axb.set_xlabel('Validation macro-F1 (same logistic regression)')
clean(axb); axb.set_title('B  Dropping OPTIONAL facts alone reproduces the loss', loc='left', fontsize=12, fontweight='bold')
fig.suptitle('Why faithful summaries still predict worse: they keep the "important" facts, and those are not the predictive ones',
             x=0.0, y=1.04, ha='left', fontsize=13.5, fontweight='bold')
fig.text(0.0, -0.08, 'A: GLOBEM = team audit of 57/111 test summaries (Amazon Nova Pro judge + review). LifeSnaps = 49 external windows; automated values re-derived from raw judge files, '
         'reviewed values from the team report (reconciliation not yet documented).\nMUST/SHOULD/OPTIONAL come from the deterministic fact-sheet rules, not predictive value. '
         'B: GLOBEM validation, n = 104, point estimates; exploratory, test set not used.', fontsize=9, color=TEXT2)
fig.tight_layout(); save(fig, 'fig6_summary_faithfulness_vs_prediction')
print('done', sorted(p.name for p in OUT.iterdir()))
