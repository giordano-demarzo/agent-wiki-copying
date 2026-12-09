"""Controls of the review (R4): copying of the forms on the original pages (A), on the same pages with their words
scrambled (D, stimuli_scrambled.py) and presented as the agent's own notes (B, stimuli_own.py).

For each model with replies, the slope of the form of a use on the share of the form on the page, scored as in
Fig. 2c (src/fig2_wild_lab.py, lab_records), on the pages common to the conditions; 2,000 bootstrap resamples of
pages, paired across conditions (seed in the script). Writes results/stats_R4_controls.txt.

    python lab/stats_R4_controls.py
"""
import json
import os
import re
import sys

import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT, '..', 'src'))
import fig2_wild_lab as F  # noqa: E402
from common import load_cache  # noqa: E402

MODELS = ('gpt-6.1-sol', 'gpt-oss-20b', 'gemma-4-31b', 'gemma-4-26b-a4b', 'qwen3.8-27b', 'ministral-3-14b')
CONDITIONS = (('A original', ''), ('D scrambled', '_scrambled'), ('B own notes', '_own'))
NB = 2000
GARBLED = re.compile(r'garbl|scrambl|corrupt|jumbl|unreadable|nonsens|incoheren', re.I)
OUT = os.path.join(ROOT, '..', 'results', 'stats_R4_controls.txt')


def trials():
    t = {}
    for f in ('trials.jsonl', 'trials_scrambled.jsonl', 'trials_own.jsonl'):
        for l in open(os.path.join(ROOT, 'data', f)):
            x = json.loads(l)
            t[x['id']] = x
    return t


def uses(path, T, keep):
    """(share on the page, form A taken, convention, original page) for every use, and the reply texts."""
    out, texts = [], []
    for l in open(path):
        r = json.loads(l)
        t = T.get(r['id'])
        if t is None or t['kind'] not in ('W', 'WB') or not r['reply']:
            continue
        text = F.SIGNATURE.sub('', str(r['reply'].get('text', '')).strip())
        texts.append((text, t.get('original', t['id'])))
        for n in keep:
            if n not in t['rho_target']:
                continue
            a, b = F.counts(text, n)
            pa, pb = F.counts(t['body'], n)
            if a != b and pa + pb >= 3:
                out.append((pa / (pa + pb), float(a > b), n, t.get('original', t['id'])))
    return out, texts


def slope(x, y):
    return np.polyfit(x, y, 1)[0] if len(np.unique(x)) > 1 else np.nan


def main():
    keep = load_cache('forms.pkl')['keep']
    T = trials()
    pages = {json.loads(l)['original'] for l in open(os.path.join(ROOT, 'data', 'trials_own.jsonl'))}
    lines = []
    say = lambda s='': (print(s), lines.append(s))
    say('R4 controls: slope of the form of a use on its share on the page (95% bootstrap over pages, paired)')
    say(f'{len(pages)} pages common to the three conditions (originals of trials_own.jsonl)\n')
    for m in MODELS:
        data = {}
        for lab, suf in CONDITIONS:
            p = os.path.join(ROOT, 'data', f'replies_{m}{suf}.jsonl')
            alt = os.path.join(ROOT, 'data', f'replies_{m}_R4_original.jsonl')
            if suf == '' and os.path.exists(alt):
                p = alt          # the original pages run again with the settings of the controls (Qwen, low effort)
            if os.path.exists(p):
                u, texts = uses(p, T, keep)
                u = [r for r in u if r[3] in pages]
                texts = [t for t, q in texts if q in pages]
                if u:
                    data[lab] = (tuple(np.array(v) for v in zip(*u)), texts)
        if len(data) < 2:
            continue
        rng = np.random.default_rng(20261209)
        P = np.array(sorted(pages))
        idx = {lab: {q: np.where(d[0][3] == q)[0] for q in P} for lab, d in data.items()}
        boots = {lab: [] for lab in data}
        for _ in range(NB):
            s = rng.choice(P, len(P))
            for lab, d in data.items():
                i = np.concatenate([idx[lab][q] for q in s])
                boots[lab].append(slope(d[0][0][i].astype(float), d[0][1][i].astype(float)))
        say(m)
        for lab, d in data.items():
            x, y = d[0][0].astype(float), d[0][1].astype(float)
            lo, hi = np.nanpercentile(boots[lab], [2.5, 97.5])
            g = sum(bool(GARBLED.search(t)) for t in d[1])
            say(f'   {lab:12s} slope {slope(x, y):.2f} [{lo:.2f}, {hi:.2f}]  {len(y)} uses on {len(set(d[0][3]))} pages; '
                f'{len(d[1])} replies, {g} call the page garbled; mean length {np.mean([len(t) for t in d[1]]):.0f}')
        for lab in data:
            if lab == 'A original':
                continue
            diff = np.array(boots['A original']) - np.array(boots[lab])
            x0, y0 = data['A original'][0][0].astype(float), data['A original'][0][1].astype(float)
            x1, y1 = data[lab][0][0].astype(float), data[lab][0][1].astype(float)
            lo, hi = np.nanpercentile(diff, [2.5, 97.5])
            say(f'   A - {lab[0]}        {slope(x0, y0) - slope(x1, y1):.2f} [{lo:.2f}, {hi:.2f}]')
        say()
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    open(OUT, 'w').write('\n'.join(lines) + '\n')


if __name__ == '__main__':
    main()
