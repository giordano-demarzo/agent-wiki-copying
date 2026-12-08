"""The mosaic of conventions in the model, on the scale used for the data: the probability that two uses of a
convention take the same form, on the same page and on two different pages. The model is run with each of the 16
conventions at its own fitted priors (the runs of Extended Data Fig. ed:perconv), 50 runs. No model is called.
Appends to results/stats_tests.txt when run with --write.
"""
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / 'src'))
import model as md  # noqa: E402
from analysis_forms import agreement, by_page  # noqa: E402
from common import load_cache  # noqa: E402


def one(args):
    par, seed, conv = args
    r = md.run(par, seed, conventions=conv)
    out = {}
    for k in conv:
        rec = r['record'][k]
        if len(rec) < 2:
            out[k] = (np.nan, np.nan, len(rec))
            continue
        pages, _, a = zip(*rec)
        s, d = agreement(by_page(pages, a))
        out[k] = (s, d, len(rec))
    return out


def compute():
    """Per-run results of the model, the fitted priors and the cached forms of the record."""
    forms = load_cache('forms.pkl')
    par = load_cache('model.pkl')['par']
    conv = {k: (float(v[0]), float(v[1])) for k, v in ((n, forms['fits'][n]) for n in forms['keep'])}
    with Pool(8) as pool:
        res = pool.map(one, [(par, seed, conv) for seed in range(md.RUNS)])
    return forms, conv, res


def main():
    forms, conv, res = compute()
    lines = ['', '=' * 100, '10. The mosaic of conventions: P(two uses take the same form), same page against different pages']
    pw = {p['name']: p for p in forms['patchwork']}
    S, D, s_m, d_m = [], [], [], []
    for k in conv:
        s = np.nanmean([r[k][0] for r in res]); d = np.nanmean([r[k][1] for r in res])
        S.append(pw[k]['same']); D.append(pw[k]['diff']); s_m.append(s); d_m.append(d)
        lines.append(f'  {k:28s} data: same page {pw[k]["same"]:.2f}, different pages {pw[k]["diff"]:.2f}; model: {s:.2f}, {d:.2f} '
                     f'(mean of {md.RUNS} runs, about {np.mean([r[k][2] for r in res]):.0f} uses per run)')
    run_same = np.array([np.nanmean([r[k][0] for k in conv]) for r in res])
    run_diff = np.array([np.nanmean([r[k][1] for k in conv]) for r in res])
    lines.append(f'  mean over the 16 conventions, data: same page {np.mean(S):.3f}, different pages {np.mean(D):.3f}, difference {np.mean(S) - np.mean(D):.3f}; '
                 f'shuffled within 3-h blocks {np.mean([pw[k]["shuffled"] for k in conv]):.3f}')
    lines.append(f'  mean over the 16 conventions, model: same page {run_same.mean():.3f} (5th to 95th percentile of runs {np.percentile(run_same, 5):.3f} to {np.percentile(run_same, 95):.3f}), '
                 f'different pages {run_diff.mean():.3f} ({np.percentile(run_diff, 5):.3f} to {np.percentile(run_diff, 95):.3f}), '
                 f'difference {np.mean(run_same - run_diff):.3f} ({np.percentile(run_same - run_diff, 5):.3f} to {np.percentile(run_same - run_diff, 95):.3f})')
    lines.append(f'  conventions with same-page agreement above different-page agreement: data {sum(a > b for a, b in zip(S, D))}/16, model {sum(a > b for a, b in zip(s_m, d_m))}/16; '
                 f'correlation across conventions of the difference, data against model: {np.corrcoef(np.array(S) - np.array(D), np.array(s_m) - np.array(d_m))[0, 1]:.2f}')
    print('\n'.join(lines))
    if '--write' in sys.argv:
        with open(ROOT.parent / 'results' / 'stats_tests.txt', 'a') as f:
            f.write('\n'.join(lines) + '\n')


if __name__ == '__main__':
    main()
