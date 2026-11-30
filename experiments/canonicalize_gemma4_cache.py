"""Convert Gemma 4 12B v6 generation outputs into the canonical summary cache used by
classifier.py and experiments/evaluate_reasoner.py.

Checks (fails loudly, never drops or repairs rows):
  * every output row has status=success and a nonempty summary
  * output IDs match the split manifest exactly (no missing, extra or duplicate IDs)
  * split comes from the manifest (the v6 scripts write split="test" on every output row;
    the value as written is recorded in the provenance sidecar)
  * the train/validation/test generation scripts are identical apart from split constants,
    so one honest protocol ID covers all splits
Writes canonical rows {sample_id, split, status, mode, protocol, summary} plus a
provenance sidecar (<out>.provenance.json) with input hashes and counts.

Usage:
  python experiments/canonicalize_gemma4_cache.py --gemma-dir ~/models/gemma4_sft \
      --splits train validation --out ~/capstone-private/gemma4_train_val.jsonl
  python experiments/canonicalize_gemma4_cache.py --gemma-dir ~/models/gemma4_sft \
      --splits test --out ~/capstone-private/gemma4_test.jsonl
"""
import argparse, hashlib, json, re
from pathlib import Path

ADAPTER = 'gemma4_12b_28day_qlora_v6/final_adapter'
SCRIPT = 'run_gemma4_12b_28day_{}_v6.py'
OUTPUTS = 'globem_prepared/gemma4_12b_28day_{}_outputs_v6.jsonl'
MANIFEST = 'globem_prepared/{}_manifest.jsonl'
SPLITS = ('train', 'validation', 'test')
# Lines that legitimately differ between the three generation scripts.
SPLIT_SPECIFIC = re.compile(r'TEST_MANIFEST =|OUTPUT_PATH =|len\(manifest\) !=|Expected exactly|'
                            r'row\.get\("split"\) !=|record found in')


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def jsonl(path):
    return [json.loads(l) for l in Path(path).read_text().splitlines() if l.strip()]


def normalized_script_sha(path):
    lines = [l for l in Path(path).read_text().splitlines() if not SPLIT_SPECIFIC.search(l)]
    return hashlib.sha256('\n'.join(lines).encode()).hexdigest()


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--gemma-dir', type=Path, required=True)
    p.add_argument('--splits', nargs='+', choices=SPLITS, required=True)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    root = a.gemma_dir.expanduser()
    if a.out.exists():
        raise SystemExit(f'Refusing to overwrite {a.out}; choose a new path')

    script_shas = {s: normalized_script_sha(root / SCRIPT.format(s)) for s in SPLITS}
    if len(set(script_shas.values())) != 1:
        raise SystemExit(f'Generation scripts differ beyond split constants: {script_shas}')
    adapter = root / ADAPTER
    adapter_sha = hashlib.sha256((sha(adapter / 'adapter_model.safetensors') +
                                  sha(adapter / 'adapter_config.json')).encode()).hexdigest()
    base = json.loads((adapter / 'adapter_config.json').read_text())['base_model_name_or_path']
    gen_sha = next(iter(script_shas.values()))
    protocol = f'{base}+qlora_v6;adapter={adapter_sha[:16]};gen={gen_sha[:16]};greedy;max_new=512'

    rows, counts, inputs, claimed = [], {}, {}, {}
    for s in a.splits:
        claimed[s] = {}
        man, out = root / MANIFEST.format(s), root / OUTPUTS.format(s)
        inputs[s] = {'manifest_sha256': sha(man), 'outputs_sha256': sha(out)}
        m = {r['sample_id']: r for r in jsonl(man)}
        o = jsonl(out)
        ids = [r['sample_id'] for r in o]
        if len(ids) != len(set(ids)):
            raise SystemExit(f'{s}: duplicate output IDs')
        if set(ids) != set(m):
            raise SystemExit(f'{s}: output IDs != manifest IDs '
                             f'(missing {len(set(m) - set(ids))}, extra {len(set(ids) - set(m))})')
        for r in o:
            if r.get('status') != 'success':
                raise SystemExit(f'{s}: non-success row {r["sample_id"]}: {r.get("status")}')
            if not isinstance(r.get('summary'), str) or not r['summary'].strip():
                raise SystemExit(f'{s}: empty summary {r["sample_id"]}')
            # The v6 generation scripts hardcode "split": "test" in every output row (copied
            # from the test script), so the output field is unreliable. The manifest is
            # authoritative: IDs must match it exactly (checked above) and its split must be s.
            if m[r['sample_id']]['split'] != s:
                raise SystemExit(f'{s}: manifest split mismatch {r["sample_id"]}')
            claimed[s][r.get('split')] = claimed[s].get(r.get('split'), 0) + 1
            rows.append({'sample_id': r['sample_id'], 'split': s.replace('validation', 'val'),
                         'status': 'success', 'mode': 'sft', 'protocol': protocol,
                         'summary': r['summary']})
        counts[s] = len(o)

    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in rows))
    prov = dict(protocol=protocol, base_model=base, adapter_dir=ADAPTER,
                adapter_sha256=adapter_sha, generation_script_normalized_sha256=gen_sha,
                generation='greedy (do_sample=False), max_new_tokens=512, max_input=16384, NF4 base',
                counts=counts, inputs=inputs, cache_sha256=sha(a.out),
                output_split_field_as_written=claimed,
                split_note='Generation scripts hardcode split="test" in output rows; split taken from manifest.',
                note='Base model Hub revision not recorded by the generation scripts (unknown).')
    Path(str(a.out) + '.provenance.json').write_text(json.dumps(prov, indent=2))
    print(json.dumps({'out': str(a.out), 'counts': counts, 'protocol': protocol}, indent=2))


if __name__ == '__main__':
    main()
