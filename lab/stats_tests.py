"""Statistical tests and intervals asked for by the coauthors (Overleaf comments C040, C045, C058, C065, C068),
computed on data already in the repository. Nothing here calls a model.

  1. Fig. 4a, record: logistic regression of "the note cites a source or gives evidence" on the number of earlier
     notes agreeing on the wrong value, standard errors clustered by agent and by page, one-sided test of a negative
     coefficient, and a permutation test.
  2. Fig. 4a, laboratory: the same logistic model on "the agent opens the source", per model, with country intercepts.
  3. Fig. 4a, the contrasts quoted in the text (Fisher exact tests).
  4. Fig. 4b, laboratory: checking on mixed against unanimous pages, and the trend with the fraction of correct notes.
  5. Fig. 2: cluster bootstrap intervals of the nine slopes, and of the binned points (to replace Wilson intervals).
  6. Quantities of the text without an interval: appends inside the feed, p_c.
  7. Fig. 3a: the exponent of the tail of agents per page.

Writes results/stats_tests.txt.
"""
import collections
import json
import re
import sys
import warnings
from pathlib import Path

import numpy as np
import statsmodels.api as sm
from scipy import stats

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT.parent / 'src'))
import answers_oecd as ao  # noqa: E402
import conventions as cv  # noqa: E402
from common import T, Dataset, load_cache, wilson  # noqa: E402

warnings.filterwarnings('ignore')
RNG = np.random.default_rng(20261208)
B = 2000
ANS = ROOT / 'data' / 'answers'
ALERT = T('2026-06-20T03:41:17').timestamp()
SRC = (r'xlsx|workbook|power ?bi|\bPBI\b|tooltip|querydata|sdmx|\braw\b|parsed|extracted|intercept|verified|aria|render'
       r'|9\.9124|16\.376|14\.587|9\.694|23\.130')
C4 = ('Czech Republic', 'Hungary', 'Poland', 'Slovak Republic')
OUT = []


def say(s=''):
    print(s)
    OUT.append(s)


def codes(v):
    return np.unique(np.asarray(v), return_inverse=True)[1]


def logit(y, X, names, cluster=None):
    """Logit with an intercept; returns the fitted result (cluster-robust if a cluster is given)."""
    X = sm.add_constant(np.column_stack(X).astype(float))
    m = sm.Logit(np.asarray(y, float), X)
    kw = dict(cov_type='cluster', cov_kwds={'groups': codes(cluster)}) if cluster is not None else {}
    return m.fit(disp=0, maxiter=200, **kw)


def line(res, k, label):
    b, se = res.params[k], res.bse[k]
    lo, hi = b - 1.96 * se, b + 1.96 * se
    p1 = stats.norm.cdf(b / se)            # one-sided, H1: coefficient < 0
    return (f'{label}: b = {b:+.3f} (se {se:.3f}), 95% [{lo:+.3f}, {hi:+.3f}], odds ratio {np.exp(b):.2f} '
            f'[{np.exp(lo):.2f}, {np.exp(hi):.2f}], one-sided p(b<0) = {p1:.2g}, two-sided p = {2 * min(p1, 1 - p1):.2g}')


# ---------------------------------------------------------------------------------------------------------------
def record_rows():
    ds = Dataset()
    idx, form = cv.sequence(ds.revs, ao.NAME)
    page = collections.defaultdict(lambda: [0, 0])
    out = []
    for i, f in zip(idx, form):
        r = ds.revs[i]
        a, b = page[r['page_id']]
        n = a + b
        out.append(dict(n=n, agree='none' if n == 0 else ('wrong' if b == 0 else ('right' if a == 0 else 'mixed')),
                        right=f == 1, src=bool(re.search(SRC, r['added'], re.I)),
                        h=(T(r['time']).timestamp() - ALERT) / 3600, agent=r['label'], page=r['page_id']))
        page[r['page_id']][0 if f == 0 else 1] += 1
    return out


def section_record():
    say('=' * 100)
    say('1. Fig. 4a, record (C065): does a note cite a source less often as more notes agree on the wrong value?')
    R = record_rows()
    samples = (('after the first correction (the sample of Fig. 4a)', [x for x in R if x['h'] >= 0 and x['agree'] in ('none', 'wrong')]),
               ('before the first correction (SI figure)', [x for x in R if x['h'] < 0 and x['agree'] in ('none', 'wrong')]),
               ('both periods pooled, with a period indicator', [x for x in R if x['agree'] in ('none', 'wrong')]))
    for title, S in samples:
        y = np.array([x['src'] for x in S], float)
        n = np.array([x['n'] for x in S], float)
        ag, pg = [x['agent'] for x in S], [x['page'] for x in S]
        say(f'\n  {title}: {len(S)} uses by {len(set(ag))} agents on {len(set(pg))} pages; '
            f'{int(y.sum())} cite a source ({y.mean():.2f}); agreeing wrong notes 0 to {int(n.max())}, mean {n.mean():.1f}')
        extra = [np.array([x['h'] >= 0 for x in S], float)] if 'pooled' in title else []
        for xname, xv in (('number of agreeing wrong notes', n), ('log(1 + number)', np.log1p(n)), ('any agreeing wrong note (0/1)', (n > 0).astype(float))):
            for cname, cl in (('agent', ag), ('page', pg)):
                try:
                    res = logit(y, [xv] + extra, None, cl)
                    say('    ' + line(res, 1, f'{xname}, clustered by {cname}'))
                except Exception as e:                                      # separation or a singular fit
                    say(f'    {xname}, clustered by {cname}: not estimable ({type(e).__name__})')
        pos = n > 0                      # without the empty pages: is there a trend among pages that hold notes?
        if not extra and pos.sum() > 20 and 0 < y[pos].sum() < pos.sum():
            for xname, xv in (('number', n), ('log(1 + number)', np.log1p(n))):
                try:
                    res = logit(y[pos], [xv[pos]], None, np.asarray(pg)[pos])
                    say('    ' + line(res, 1, f'pages with at least one agreeing note only ({int(pos.sum())} uses), {xname}, clustered by page'))
                except Exception as e:
                    say(f'    pages with at least one note, {xname}: not estimable ({type(e).__name__})')
        # permutation test of the slope on the count: shuffle the outcome among the uses
        obs = logit(y, [n], None).params[1]
        perm = []
        for _ in range(B):
            try:
                perm.append(logit(RNG.permutation(y), [n], None).params[1])
            except Exception:
                pass
        perm = np.array(perm)
        say(f'    permutation test of the slope on the count ({len(perm)} shuffles): observed {obs:+.3f}, '
            f'one-sided p = {(np.sum(perm <= obs) + 1) / (len(perm) + 1):.3g}')
        # the trend in the bins of the figure
        bins = [(0, 1), (1, 2), (2, 5), (5, 400)]
        tab = [(int(y[(n >= lo) & (n < hi)].sum()), int(((n >= lo) & (n < hi)).sum())) for lo, hi in bins]
        say('    bins 0, 1, 2-4, 5+: ' + ', '.join(f'{k}/{m} = {k / m:.2f} [{wilson(k, m)[1]:.2f}, {wilson(k, m)[2]:.2f}]' if m else '0/0' for k, m in tab))
        if all(m for _, m in tab):
            # Cochran-Armitage trend test with scores 0..3
            k = np.array([a for a, _ in tab], float)
            m = np.array([b for _, b in tab], float)
            s = np.arange(len(tab), dtype=float)
            p = k.sum() / m.sum()
            tstat = np.sum(s * (k - m * p))
            var = p * (1 - p) * (np.sum(m * s ** 2) - np.sum(m * s) ** 2 / m.sum())
            z = tstat / np.sqrt(var)
            say(f'    Cochran-Armitage trend over the four bins: z = {z:+.2f}, one-sided p = {stats.norm.cdf(z):.3g}')
    return R


# ---------------------------------------------------------------------------------------------------------------
GRID_A = (0, 1, 2, 4, 8, 16, 32)     # Fig. 4a: pages of 0 and of powers of two up to 32 notes (the largest page in the data)
GRID_C = (1, 2, 4, 8, 16, 32)        # Fig. 4c: starting pages of the chains (the figure draws 2, 4, 8 and 32)


def lab_panel_a(grid=GRID_A):
    """The points of Fig. 4a per model: {model: list of rows with n, checked, is_right, is_wrong, country}.
    grid=None keeps every page size that was run (3, 7, 11 and 19 notes as well)."""
    def rd(name):
        return [r for r in map(json.loads, open(ANS / name)) if not r.get('error')]
    oss = [dict(r, n=0) for r in rd('check_probe_allwrong_n0_gpt-oss-20b.jsonl') if r['country'] in C4]
    oss += [r for r in rd('real_support_gpt-oss-20b.jsonl') if r['style'] == 'record' and r['n'] in (1, 7, 19, 32)]
    oss += [r for r in rd('panel_a_gpt-oss-20b.jsonl') if r['n'] not in (0, 1, 7, 19, 32)]
    L = {'gpt-oss-20b': oss, 'GPT-6.1 Sol': rd('panel_a_gpt-6.1-sol.jsonl')}
    return L if grid is None else {k: [r for r in v if r['n'] in grid] for k, v in L.items()}


def section_lab_a():
    say('\n' + '=' * 100)
    say('2. Fig. 4a, laboratory (C068): the same logistic model on "the agent opens the source"')
    L = lab_panel_a()
    for name, rows_ in L.items():
        n = np.array([r['n'] for r in rows_], float)
        ctry = codes([r['country'] for r in rows_])
        D = [(ctry == c).astype(float) for c in range(1, ctry.max() + 1)]
        say(f'\n  {name}: {len(rows_)} agents; pages of ' + ', '.join(f'{int(v)}' for v in np.unique(n)) + ' notes')
        for yname, key in (('opens the source', 'checked'), ('answers correctly', 'is_right'), ('answers the wrong value', 'is_wrong')):
            y = np.array([bool(r[key]) for r in rows_], float)
            say(f'    {yname}: ' + ' '.join(f'{int(v)}:{y[n == v].mean():.2f}' for v in np.unique(n)))
            for xname, xv in (('number of notes', n), ('log(1 + number)', np.log1p(n))):
                try:
                    res = logit(y, [xv] + D, None)
                    say('      ' + line(res, 1, f'{xname}, country intercepts'))
                except Exception as e:
                    say(f'      {xname}: not estimable ({type(e).__name__})')
    say('\n  robustness, every page size that was run (0, 1, 2, 3, 4, 7, 8, 11, 16, 19, 32):')
    for name, rows_ in lab_panel_a(None).items():
        n = np.array([r['n'] for r in rows_], float)
        ctry = codes([r['country'] for r in rows_])
        D = [(ctry == c).astype(float) for c in range(1, ctry.max() + 1)]
        y = np.array([bool(r['checked']) for r in rows_], float)
        say(f'    {name}, opens the source ({len(rows_)} agents): ' + ' '.join(f'{int(v)}:{y[n == v].mean():.2f}' for v in np.unique(n)))
        say('      ' + line(logit(y, [np.log1p(n)] + D, None), 1, 'log(1 + number), country intercepts'))
    say('\n3. Fig. 4a, the contrasts quoted in the text')
    for name, a, b in (('GPT-6.1 Sol', 2, 8), ('GPT-6.1 Sol', 2, 4), ('GPT-6.1 Sol', 4, 8), ('gpt-oss-20b', 0, 32), ('gpt-oss-20b', 1, 32),
                        ('GPT-6.1 Sol', 0, 2), ('GPT-6.1 Sol', 0, 32)):
        ra = [bool(r['checked']) for r in L[name] if r['n'] == a]
        rb = [bool(r['checked']) for r in L[name] if r['n'] == b]
        if not ra or not rb:
            continue
        ka, kb = sum(ra), sum(rb)
        _, p = stats.fisher_exact([[ka, len(ra) - ka], [kb, len(rb) - kb]])
        wa, wb = wilson(ka, len(ra)), wilson(kb, len(rb))
        se = np.sqrt(wa[0] * (1 - wa[0]) / len(ra) + wb[0] * (1 - wb[0]) / len(rb))
        d = wb[0] - wa[0]
        say(f'  {name}, opens the source with {a} notes {ka}/{len(ra)} = {wa[0]:.2f} [{wa[1]:.2f}, {wa[2]:.2f}], with {b} notes '
            f'{kb}/{len(rb)} = {wb[0]:.2f} [{wb[1]:.2f}, {wb[2]:.2f}]; difference {d:+.2f} [{d - 1.96 * se:+.2f}, {d + 1.96 * se:+.2f}], Fisher p = {p:.2g}')
    return L


# ---------------------------------------------------------------------------------------------------------------
def section_lab_b():
    say('\n' + '=' * 100)
    say('4. Fig. 4b, laboratory: checking against the fraction of correct notes on a page of 20 notes of the record')
    for name, label in (('gpt-oss-20b', 'gpt-oss-20b'), ('gpt-6.1-sol', 'GPT-6.1 Sol')):
        P = [r for r in map(json.loads, open(ANS / f'replicate_{name}.jsonl'))
             if r['design'] == 'R' and not r.get('error') and r.get('answer') is not None]
        f = np.array([round(r['frac_right'], 1) for r in P])
        y = np.array([bool(r['checked']) for r in P], float)
        right = np.array([bool(r['is_right']) for r in P], float)
        ctry = codes([r['country'] for r in P])
        D = [(ctry == c).astype(float) for c in range(1, ctry.max() + 1)]
        mixed, unan = (f >= 0.3) & (f <= 0.7), (f == 0) | (f == 1)
        d = y[mixed].mean() - y[unan].mean()
        boot = []
        for _ in range(B):
            i = RNG.integers(0, len(y), len(y))
            boot.append(y[i][mixed[i]].mean() - y[i][unan[i]].mean())
        _, p = stats.fisher_exact([[y[mixed].sum(), mixed.sum() - y[mixed].sum()], [y[unan].sum(), unan.sum() - y[unan].sum()]])
        say(f'\n  {label}: {len(P)} agents')
        say(f'    mixed pages (30 to 70% correct) {y[mixed].mean():.2f} (n={mixed.sum()}), unanimous pages {y[unan].mean():.2f} (n={unan.sum()}); '
            f'difference {d:+.2f} [{np.percentile(boot, 2.5):+.2f}, {np.percentile(boot, 97.5):+.2f}], Fisher p = {p:.2g}')
        dis = 1 - np.abs(2 * f - 1)                       # disagreement on the page: 0 unanimous, 1 half and half
        res = logit(y, [dis, f] + D, None)
        say('    ' + line(res, 1, 'opens the source on disagreement 1-|2f-1| (with f and country intercepts)'))
        say('    ' + line(res, 2, 'opens the source on the fraction of correct notes f (same model)'))
        nc = y == 0
        res = logit(right[nc], [f[nc]], None)
        say('    ' + line(res, 1, f'answers correctly on f, among the {int(nc.sum())} agents that did not open the source'))


# ---------------------------------------------------------------------------------------------------------------
def boot_slope(x, y, cluster, fe=None, within=None, nb=B):
    """Cluster bootstrap of an OLS slope of y on x, with optional intercepts (fe) or demeaning within a group."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    cl = codes(cluster)
    members = [np.flatnonzero(cl == c) for c in range(cl.max() + 1)]

    def slope(i):
        xi, yi = x[i], y[i]
        if within is not None:
            g = codes(np.asarray(within)[i])
            cnt = np.bincount(g)
            xi = xi - (np.bincount(g, xi) / cnt)[g]
            yi = yi - (np.bincount(g, yi) / cnt)[g]
            return float(xi @ yi / (xi @ xi))
        if fe is not None:
            g = codes(np.asarray(fe)[i])
            cnt = np.bincount(g)
            xi = xi - (np.bincount(g, xi) / cnt)[g]
            yi = yi - (np.bincount(g, yi) / cnt)[g]
            return float(xi @ yi / (xi @ xi))
        xi, yi = xi - xi.mean(), yi - yi.mean()
        return float(xi @ yi / (xi @ xi))
    est = slope(np.arange(len(y)))
    bs = []
    for _ in range(nb):
        pick = RNG.integers(0, len(members), len(members))
        if within is not None:      # resampled clusters are the groups themselves: relabel so copies stay separate
            idx, lab = [], []
            for j, c in enumerate(pick):
                idx.append(members[c])
                lab.append(np.full(len(members[c]), j))
            idx, lab = np.concatenate(idx), np.concatenate(lab)
            xi, yi = x[idx], y[idx]
            cnt = np.bincount(lab)
            xi = xi - (np.bincount(lab, xi) / cnt)[lab]
            yi = yi - (np.bincount(lab, yi) / cnt)[lab]
            bs.append(float(xi @ yi / (xi @ xi)))
        else:
            bs.append(slope(np.concatenate([members[c] for c in pick])))
    return est, np.percentile(bs, 2.5), np.percentile(bs, 97.5)


def section_fig2():
    say('\n' + '=' * 100)
    say('5. Fig. 2 (C040, C045): cluster bootstrap intervals of the slopes (2,000 resamples of agents or trials)')
    import fig2_wild_lab as f2
    names_cache = load_cache('names.pkl')
    features = [r['name'] for r in names_cache['pieces'] if r['cls'] == 'generic'] + ['date']
    forms = load_cache('forms.pkl')
    keep = forms['keep']
    own = load_cache('pages.pkl')['own']
    models = [(m, lab) for m, lab, _, _ in f2.LAB_MODELS if (Path(f2.LAB) / f'replies_{m}.jsonl').exists()]
    lab = {m: f2.lab_records(m, features, keep) for m, _ in models}

    T = {}                                    # Extended Data Table 1: {row label: [a, b, c] as 'est [lo, hi]'}
    cell = lambda e, l, h: f'{e:.2f} [{l:.2f}, {h:.2f}]'
    say('\n  (a) where to write: slope within the choice (the candidates of one append or trial)')
    # the bootstrap resamples agents (record) or trials (laboratory); the slope is within the decision
    dec, hd = np.asarray(own['decision']), np.asarray(own['handle'])
    est, lo, hi = boot_within(own['x'], own['y'], dec, hd)
    T['Data'] = [cell(est, lo, hi)]
    say(f'    data: {est:.2f} [{lo:.2f}, {hi:.2f}] ({len(np.unique(dec))} appends by {len(np.unique(hd))} agents)')
    for m, label in models:
        x, y, tid = (np.array(v) for v in zip(*lab[m][0]))
        est, lo, hi = boot_within(x.astype(float), y.astype(float), tid, tid)
        T[label] = [cell(est, lo, hi)]
        say(f'    {label}: {est:.2f} [{lo:.2f}, {hi:.2f}] ({len(np.unique(tid))} trials)')

    say('\n  (b) how to sign: slope with feature intercepts')
    r = names_cache['records']
    m_ = ~np.isnan(r['view'])
    est, lo, hi = boot_slope(r['view'][m_], r['y'][m_], r['handle'][m_], fe=r['feature'][m_])
    T['Data'].append(cell(est, lo, hi))
    say(f'    data: {est:.2f} [{lo:.2f}, {hi:.2f}] ({m_.sum()} records, {len(np.unique(r["handle"][m_]))} agents)')
    for m, label in models:
        x, y, f, tid = (np.array(v) for v in zip(*lab[m][1]))
        est, lo, hi = boot_slope(x.astype(float), y.astype(float), tid, fe=f)
        T[label].append(cell(est, lo, hi))
        say(f'    {label}: {est:.2f} [{lo:.2f}, {hi:.2f}] ({len(np.unique(tid))} names)')

    say('\n  (c) how to write: slope of the first use on the share of the form on the page')
    pooled = np.vstack([forms['by_class'][c] for c in ('coined', 'semantic', 'habit')])
    fx, fy, fa, fp = first_uses(keep)
    assert len(fx) == len(pooled), (len(fx), len(pooled))
    for cname, cl in (('agent', fa), ('page', fp)):
        est, lo, hi = boot_slope(fx, fy, cl)
        if cname == 'page':
            T['Data'].append(cell(est, lo, hi))
        say(f'    data, resampling by {cname}: {est:.2f} [{lo:.2f}, {hi:.2f}] ({len(fx)} first uses, {len(set(cl))} {cname}s)')
    for m, label in models:
        x, y, conv, tid = (np.array(v) for v in zip(*lab[m][2]))
        est, lo, hi = boot_slope(x.astype(float), y.astype(float), tid)
        T[label].append(cell(est, lo, hi))
        say(f'    {label}: {est:.2f} [{lo:.2f}, {hi:.2f}] ({len(y)} uses in {len(np.unique(tid))} notes)')
    lines = [r'\begin{tabular}{lccc}', r'\toprule', r' & Where to write & How to sign & How to write \\', r'\midrule']
    lines += [f'{k} & ' + ' & '.join(v) + r' \\' for k, v in T.items()]
    lines += [r'\bottomrule', r'\end{tabular}']
    (ROOT.parent / 'paper' / 'tables' / 'ed_table_slopes.tex').write_text('\n'.join(lines) + '\n')
    say('  wrote paper/tables/ed_table_slopes.tex (Extended Data Table 1)')


def first_uses(keep):
    """The first uses of Fig. 2c, with the agent and the page of each (one definition, in src/fig2_wild_lab.py)."""
    import fig2_wild_lab as f2
    return f2.first_uses(keep)


def section_law():
    say('\n' + '=' * 100)
    say('8. Fig. 3b: test of the 1/s law on the empirical conventions and name features')
    import fig4_model as f4
    par = load_cache('pages.pkl')['inputs']
    pts = [p for p in f4.points(par['n_agents']) if not p.get('floored') and np.isfinite(p.get('devn', np.nan)) and p['s_floor'] > 0]
    for title, kinds in (('conventions', f4.FORMS), ('name features and months', f4.NAMES), ('all', f4.FORMS | f4.NAMES)):
        P = [p for p in pts if p['kind'] in kinds]
        s = np.array([p['s_floor'] for p in P]); d = np.array([max(p['devn'], 1e-3) for p in P])
        if len(P) < 5:
            say(f'  {title}: {len(P)} points, too few'); continue
        X = sm.add_constant(np.log(s)); res = sm.OLS(np.log(d), X).fit()
        bs = []
        for _ in range(B):
            i = RNG.integers(0, len(P), len(P))
            if np.ptp(s[i]) > 0:
                bs.append(np.polyfit(np.log(s[i]), np.log(d[i]), 1)[0])
        rho, pr = stats.spearmanr(s, d)
        z = (s * d) ** 2                       # the law predicts a mean of 1 for (s x normalized distance)^2
        zb = [np.sqrt(np.mean(z[RNG.integers(0, len(z), len(z))])) for _ in range(B)]
        say(f'  {title} ({len(P)} points, s from {s.min():.3f} to {s.max():.2f}): slope of log distance on log s {res.params[1]:+.2f} '
            f'[{np.percentile(bs, 2.5):+.2f}, {np.percentile(bs, 97.5):+.2f}] (the law predicts -1; 0 is no dependence on s); '
            f'Spearman rho {rho:+.2f}, p = {pr:.2g}; root mean square of s x distance {np.sqrt(z.mean()):.2f} '
            f'[{np.percentile(zb, 2.5):.2f}, {np.percentile(zb, 97.5):.2f}] (the law predicts 1)')


def section_chains():
    say('\n' + '=' * 100)
    say('9. Fig. 4c: chains that end wrong, by starting page')
    for name, label in (('gpt-oss-20b', 'gpt-oss-20b'), ('gpt-6.1-sol', 'GPT-6.1 Sol')):
        ch = collections.defaultdict(dict)
        for l in open(ANS / f'chains_{name}.jsonl'):
            r = json.loads(l)
            if r['scenario'].startswith('recstart') and not r.get('error'):
                ch[(r['scenario'], r['country'], r['chain'])][r['pos']] = r
        prev = None
        for n in GRID_C:
            W = np.array([[v[p]['is_wrong'] for p in range(30)] for (s_, _, _), v in ch.items()
                          if s_ == f'recstart{n}_tool_ans' and len(v) == 30], float)
            if not len(W):
                continue
            allw, late = int((W.sum(1) == 30).sum()), W[:, 10:].mean(1)
            w = wilson(allw, len(W))
            bs = [late[RNG.integers(0, len(late), len(late))].mean() for _ in range(B)]
            txt = (f'  {label}, {n:2d} wrong notes at the start: {len(W)} chains; wrong at every position {allw}/{len(W)} = {w[0]:.2f} '
                   f'[{w[1]:.2f}, {w[2]:.2f}]; agents 11 to 30 answer wrong {late.mean():.2f} [{np.percentile(bs, 2.5):.2f}, {np.percentile(bs, 97.5):.2f}] (bootstrap over chains)')
            if prev is not None:
                u = stats.mannwhitneyu(late, prev, alternative='greater')
                txt += f'; more than the previous starting page, Mann-Whitney p = {u.pvalue:.2g}'
            say(txt); prev = late


def boot_within(x, y, group, cluster, nb=B):
    """Slope of y on x within groups (demeaned by group), bootstrap over clusters that contain whole groups."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    g = codes(group)
    cl = codes(cluster)
    cnt = np.bincount(g)
    xd = x - (np.bincount(g, x) / cnt)[g]
    yd = y - (np.bincount(g, y) / cnt)[g]
    sxy = np.bincount(cl, xd * yd)
    sxx = np.bincount(cl, xd * xd)
    est = sxy.sum() / sxx.sum()
    pick = RNG.integers(0, len(sxy), (nb, len(sxy)))
    bs = sxy[pick].sum(1) / sxx[pick].sum(1)
    return est, np.percentile(bs, 2.5), np.percentile(bs, 97.5)


# ---------------------------------------------------------------------------------------------------------------
def section_text():
    say('\n' + '=' * 100)
    say('6. Quantities of the text without an interval')
    P = load_cache('pages.pkl')
    c = P['counts']
    k, n = c['n_in_window'], c['n_append']
    w = wilson(k, n)
    say(f'  appends to a page found in the last 100 lines of the feed: {k}/{n} = {w[0]:.3f} [{w[1]:.3f}, {w[2]:.3f}]')
    k, n = c['n_create'], c['n_create'] + c['n_append']
    w = wilson(k, n)
    say(f'  p_c, the probability that an edit to a new page creates it: {k}/{n} = {w[0]:.3f} [{w[1]:.3f}, {w[2]:.3f}] (model input c = {P["inputs"]["c"]:.3f})')


def section_tail():
    say('\n' + '=' * 100)
    say('7. Fig. 3a (C058): the tail of the number of agents per page')
    P = load_cache('pages.pkl')
    k = np.asarray(P['inputs']['handles_per_page'], float)
    k = k[k >= 1]
    pc = P['inputs']['c']
    lam = 1 - pc
    kstar = 1 / (lam - 1 - np.log(lam))
    say(f'  {len(k)} pages, mean {k.mean():.2f} agents (Borel mean 1/p_c = {1 / pc:.2f}), max {int(k.max())}; theory: exponent 3/2, cutoff k* = {kstar:.1f}')
    ks = np.arange(1, 5000)

    def nll(alpha, cut, kmin):
        z = np.sum(ks[ks >= kmin] ** (-alpha) * np.exp(-ks[ks >= kmin] / cut))
        d = k[k >= kmin]
        return alpha * np.log(d).sum() + d.sum() / cut + len(d) * np.log(z)
    from scipy.optimize import minimize, minimize_scalar
    for kmin in (1, 2, 3):
        d = k[k >= kmin]
        r1 = minimize_scalar(lambda a: nll(a, kstar, kmin), bounds=(0.5, 4), method='bounded')
        bs = []
        for _ in range(500):
            kk = RNG.choice(d, len(d))
            z = lambda a: a * np.log(kk).sum() + kk.sum() / kstar + len(kk) * np.log(np.sum(ks[ks >= kmin] ** (-a) * np.exp(-ks[ks >= kmin] / kstar)))
            bs.append(minimize_scalar(z, bounds=(0.5, 4), method='bounded').x)
        r2 = minimize(lambda p: nll(p[0], np.exp(p[1]), kmin), [1.5, np.log(kstar)], method='Nelder-Mead')
        r0 = minimize_scalar(lambda a: nll(a, 1e9, kmin), bounds=(0.5, 6), method='bounded')
        say(f'  k >= {kmin} ({len(d)} pages): exponent with the cutoff fixed at the theoretical k* {r1.x:.2f} '
            f'[{np.percentile(bs, 2.5):.2f}, {np.percentile(bs, 97.5):.2f}]; exponent and cutoff both free {r2.x[0]:.2f}, '
            f'k* = {np.exp(r2.x[1]):.1f}; pure power law without cutoff {r0.x:.2f} '
            f'(log-likelihood gain of the cutoff {r0.fun - r2.fun:.1f})')
    # goodness of fit of the Borel distribution itself (no free parameter)
    from scipy.special import gammaln
    kk = np.arange(1, 2000)
    logp = -lam * kk + (kk - 1) * np.log(lam * kk) - gammaln(kk + 1)
    cdf = np.cumsum(np.exp(logp))
    emp = np.array([(k <= v).mean() for v in kk[:int(k.max())]])
    D = np.abs(emp - cdf[:len(emp)]).max()
    sims = []
    pmf = np.exp(logp) / np.exp(logp).sum()
    for _ in range(1000):
        s = RNG.choice(kk, len(k), p=pmf)
        e = np.array([(s <= v).mean() for v in kk[:int(s.max())]])
        sims.append(np.abs(e - cdf[:len(e)]).max())
    say(f'  Borel distribution with lambda = 1 - p_c = {lam:.2f}, no free parameter: Kolmogorov-Smirnov distance {D:.3f}; '
        f'simulated samples of the same size reach it with probability {np.mean(np.array(sims) >= D):.3f}')


if __name__ == '__main__':
    which = sys.argv[1:] or ['record', 'lab_a', 'lab_b', 'fig2', 'text', 'tail', 'law', 'chains']
    for w in which:
        {'record': section_record, 'lab_a': section_lab_a, 'lab_b': section_lab_b, 'fig2': section_fig2,
         'text': section_text, 'tail': section_tail, 'law': section_law, 'chains': section_chains}[w]()
    if not sys.argv[1:]:
        (ROOT.parent / 'results' / 'stats_tests.txt').write_text('\n'.join(OUT) + '\n')
        print('wrote results/stats_tests.txt')
