"""Placebo of the name result (Table 1B): the names of agents a newcomer could not see.

A referee may argue that the agents in the feed are the recent ones, so that a
prompt drifting over time would give the feed coefficient without any copying.
The future agents of a newcomer are as close to it in time but invisible to it:
the agents of its own task family first observed after its first edit, within
the next W revisions of the wiki (W = 100; 50 and 200 as robustness; and a
"far future" group first observed 100 to 300 revisions after). Their share of
each feature enters the regression of Table 1B as one more regressor.

Future agents could see the newcomer and copy it, which inflates their
coefficient: the test is conservative, and no correction is attempted.

Everything is built with the functions of names.py and identification.py; the
script first reproduces Table 1B and stops if it does not. No existing output
is changed: the report goes to results/names_placebo/report.txt.

    python src/names_placebo.py
"""
import os
import sys

import numpy as np

from common import Dataset, fit_full, load_cache, share, wald
import identification as idf
import names as nm

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results', 'names_placebo')
TABLE_1B = dict(n=9728, b=(0.11, 0.44, 0.14, 0.08))     # task x 3 h specification, as printed
WINDOWS = {'next 100 revisions': (0, 100), 'next 50 revisions': (0, 50), 'next 200 revisions': (0, 200),
           'far future, 100 to 300 revisions': (100, 300)}
NAMES = ['page', 'feed', 'out of view', 'other tasks', 'no page (indicator)', 'future']


def future_groups(ds, lo, hi):
    """For every handle, the handles of its own task family whose first edit is
    more than `lo` and at most `hi` revisions of the wiki after its own."""
    ts = np.array([T_(r['time']) for r in ds.revs_all])
    birth = np.array([ds.birth[h].timestamp() for h in ds.handles])
    pos = np.searchsorted(ts, birth)                     # position of the first edit in the feed of all revisions
    fam = np.array([ds.first_family[h] for h in ds.handles])
    order = np.argsort(pos, kind='stable')
    sorted_pos = pos[order]
    out = []
    for i in range(len(ds.handles)):
        a = np.searchsorted(sorted_pos, pos[i] + lo, side='right')
        b = np.searchsorted(sorted_pos, pos[i] + hi, side='right')
        cand = order[a:b]
        out.append([h for h in cand if h != i and fam[h] == fam[i] and birth[h] > birth[i]])
    return out


def T_(t):
    from common import T
    return T(t).timestamp()


def future_shares(ds, feats, groups, fut, kmin=nm.MIN_GROUP):
    """The share of each feature among the future agents, in the order of nm.records."""
    vals, sizes = [], []
    for i, g in enumerate(groups):
        if not nm.in_sample(g):
            continue
        sizes.append(len(fut[i]))
        for t, v in feats.items():
            vals.append(share(v, fut[i], kmin))
    return np.array(vals, float), np.array(sizes)


def estimate(r, fut, complete):
    """Table 1B regression with the future share; `complete` keeps only records
    where it is defined, otherwise it is set to zero with a missing indicator."""
    miss = np.isnan(fut).astype(float)
    cols = [r['page0'], r['feed'], r['out'], r['other'], r['no_page'], np.nan_to_num(fut)]
    if not complete:
        cols.append(miss)
    X = np.column_stack(cols)
    m = np.all(~np.isnan(X), axis=1) & ~np.isnan(np.column_stack([r['page0'], r['feed'], r['out'], r['other']])).any(1)
    if complete:
        m &= ~np.isnan(fut)
    cols, y = [X[m, j] for j in range(X.shape[1])], r['y'][m]
    feat, handle, fam = r['feature'][m], r['handle'][m], r['family'][m]
    tb = idf.fe(fam, r['block'][m])
    res = {}
    for spec, groups in (('feature + task x 3 h', (feat, tb)), ('feature x task + task x 3 h', (idf.fe(feat, fam), tb))):
        b, cov, _ = fit_full(cols, y, groups, cluster=handle)
        k = len(b)
        c = lambda i, j: [1 if q == i else -1 if q == j else 0 for q in range(k)]
        res[spec] = dict(b=b, se=np.sqrt(np.diag(cov)), n=int(m.sum()), agents=len(np.unique(handle)),
                         wald={'feed - future': (b[1] - b[5],) + wald(b, cov, c(1, 5)),
                               'out of view - future': (b[2] - b[5],) + wald(b, cov, c(2, 5))},
                         se_diff={'feed - future': float(np.sqrt(np.array(c(1, 5)) @ cov @ np.array(c(1, 5)))),
                                  'out of view - future': float(np.sqrt(np.array(c(2, 5)) @ cov @ np.array(c(2, 5))))})
    return res


def main():
    os.makedirs(OUT, exist_ok=True)
    lines = []
    say = lambda s='': (print(s), lines.append(s))
    ds = Dataset()
    names_ = load_cache('names.pkl')
    generic = [p['name'] for p in names_['pieces'] if p['cls'] == 'generic']
    feats = {t: nm.indicators(ds, [t]) for t in generic}           # as identification.main
    feats['date'] = np.array([bool(nm.DATE.search(h)) for h in ds.handles], float)
    groups = nm.exposure_groups(ds)
    r = nm.records(ds, feats, groups)

    # 1. Table 1B as printed
    base = idf.fit_names(r)
    say('Placebo of the name result: the names of future agents of the same task (records clustered by agent)')
    say(f'\n1. Table 1B reproduced, task x 3 h specification: n={base["n"]}; page {base["b1"][0]:.2f}, feed {base["b1"][1]:.2f}, '
        f'out of view {base["b1"][2]:.2f}, other tasks {base["b1"][3]:.2f}')
    ok = base['n'] == TABLE_1B['n'] and np.allclose(np.round(base['b1'][:4], 2), TABLE_1B['b'])
    if not ok:
        say(f'   DOES NOT MATCH the printed table {TABLE_1B}; stopping.')
        open(os.path.join(OUT, 'report.txt'), 'w').write('\n'.join(lines) + '\n')
        sys.exit(1)
    say('   matches the printed table.')

    for w, (lo, hi) in WINDOWS.items():
        fut = future_groups(ds, lo, hi)
        fs, sizes = future_shares(ds, feats, groups, fut)
        defined = (sizes >= nm.MIN_GROUP)
        feed_sizes = np.array([len(g['in_feed_any']) for g in groups if nm.in_sample(g)])
        say(f'\n2. Future agents: {w}')
        say(f'   newcomers in the sample {len(sizes)}; future group of >= {nm.MIN_GROUP} agents for {defined.sum()} '
            f'({defined.mean():.0%}); mean size {sizes.mean():.1f} (where defined {sizes[defined].mean():.1f}); '
            f'same-task agents in the feed, mean {feed_sizes.mean():.1f}')
        for complete, lab in ((True, 'records with the future share defined'),
                              (False, 'all records, future share 0 and a missing indicator')):
            res = estimate(r, fs, complete)
            for spec, e in res.items():
                say(f'   [{lab}; {spec}] n={e["n"]} records, {e["agents"]} agents')
                for j, nme in enumerate(NAMES):
                    lo_, hi_ = e['b'][j] - 1.96 * e['se'][j], e['b'][j] + 1.96 * e['se'][j]
                    say(f'      {nme:22s} {e["b"][j]:6.3f}  s.e. {e["se"][j]:.3f}  [{lo_:.3f}, {hi_:.3f}]')
                if not complete:
                    say(f'      {"future missing (ind.)":22s} {e["b"][6]:6.3f}  s.e. {e["se"][6]:.3f}')
                for c, (d, stat, p) in e['wald'].items():
                    sd = e['se_diff'][c]
                    say(f'      Wald {c:20s} {d:6.3f}  s.e. {sd:.3f}  [{d - 1.96 * sd:.3f}, {d + 1.96 * sd:.3f}]  chi2 {stat:.1f}, p {p:.2g}')
    open(os.path.join(OUT, 'report.txt'), 'w').write('\n'.join(lines) + '\n')


if __name__ == '__main__':
    main()
