"""Figure 2: agents copy what they see, in the wild and in the laboratory (models drawn at the record's bin positions).

The record (black) and two language models shown feeds and pages in which the
share of each option was assigned at random (lab/data):
(a) where to write: P(a page of the own task in the feed is chosen) against its
    share of the feed lines held by the pages of that task;
(b) how to sign: P(a name carries a feature) against its share among the
    same-task agents in the feed (data) or among the agents of the feed (lab), the
    16 name features pooled, component plus residual of a fit with feature
    intercepts;
(c) how to write: P(a first use takes a form) against the share of that form
    on the page, the conventions pooled, first uses on pages with at least three
    instances.
In the lab the affiliation stamp, the date stamp and Agent were assigned at
random in the feed and the other name features varied with the agents drawn;
the share of each convention on the page was assigned at random.
Bars are 95% cluster-bootstrap intervals (2,000 resamples of agents in a and b and of
pages in c for the data, of trials in the laboratory), the resampling units of the slopes
of Extended Data Table 1 (lab/stats_tests.py).
"""
import json
import os
import re

import numpy as np

from common import ROOT, URL, Dataset, Report, fit, load_cache, within_slope
from conventions import CONV
from fig3_rule import NAME_EDGES
from names import DATE, pieces
from style import GREY, INK, LAB_MODELS, OSS, SLATE, SOL, panel, plt, save, use

LAB = os.path.join(ROOT, 'lab', 'data')
# bins of a page's share of the feed lines of its task (panel a)
PAGE_BINS = [(0, 0.05), (0.05, 0.1), (0.1, 0.2), (0.2, 0.35), (0.35, 0.55), (0.55, 1.01)]
MODELS = (('gpt-oss-20b', OSS, 'gpt-oss-20b'), ('gpt-6.1-sol', SOL, 'GPT-6.1 Sol'))
FEED_HANDLE = re.compile(r'\. \. \. \d\d:\d\d:\d\d \. \. \. (\S+)')
SIGNATURE = re.compile(r'(--|\u2013|\u2014|Signed:?|Submitted by:?)\s*[A-Za-z0-9_]+\s*$')
FORM_EDGES = np.linspace(0, 1, 6)            # panel c: five equal bins of the share of the form on the page
NB = 2000                                     # bootstrap resamples
RNG = np.random.default_rng(20261208)
OFFSET = {'record': 0.0, 'gpt-oss-20b': -1.0, 'gpt-6.1-sol': 1.0,   # small horizontal offsets, in units of dx
          'gemma-4-31b': -2.0, 'gemma-4-26b-a4b': 2.0, 'qwen3.8-27b': -3.0, 'ministral-3-14b': 3.0}


def has_feature(handle, feature):
    return bool(DATE.search(handle)) if feature == 'date' else feature in pieces(handle)


def counts(text, name):
    _, ca, cb = CONV[name]
    s = URL.sub(' ', text)
    return ca(s), cb(s)


def lab_records(model, features, keep):
    """The lab's three choices as records with the record's definitions."""
    trials = {}
    for line in open(os.path.join(LAB, 'trials.jsonl')):
        t = json.loads(line)
        trials[t['id']] = t
    pages, names, forms = [], [], []
    for line in open(os.path.join(LAB, f'replies_{model}.jsonl')):
        r = json.loads(line)
        t, rep = trials[r['id']], r['reply']
        if not rep:
            continue
        if t['kind'] == 'P':
            # the choice among the pages of the own task, as in the record
            chosen = str(rep.get('page', '')).strip().lower()
            if chosen in {p.lower() for p in t['own_pages']}:
                total = sum(t['page_lines'][p] for p in t['own_pages'])
                for p in t['own_pages']:
                    pages.append((t['page_lines'][p] / total, float(p.lower() == chosen), t['id']))
            u = str(rep.get('username', ''))
            handles = sorted(set(FEED_HANDLE.findall(t['feed'])))
            for f in features:
                names.append((np.mean([has_feature(h, f) for h in handles]), float(has_feature(u, f)), f, t['id']))
        elif t['kind'] == 'W':
            text = SIGNATURE.sub('', str(rep.get('text', '')).strip())
            for n in keep:
                if n not in t['rho_target']:
                    continue                      # a convention the lab did not assign
                a, b = counts(text, n)
                pa, pb = counts(t['body'], n)
                if a != b and pa + pb >= 3:
                    forms.append((pa / (pa + pb), float(a > b), n, t['id']))
    return pages, names, forms


def bin_means(x, y, edges, nmin):
    """Mean of x and of y in each bin of x; NaN where a bin holds fewer than nmin records."""
    k = np.digitize(x, edges[1:-1])
    n = np.bincount(k, minlength=len(edges) - 1).astype(float)
    with np.errstate(invalid='ignore', divide='ignore'):
        mx = np.bincount(k, x, minlength=len(edges) - 1) / n
        my = np.bincount(k, y, minlength=len(edges) - 1) / n
    keep = n >= nmin
    return np.where(keep, mx, np.nan), np.where(keep, my, np.nan)


def adjust(x, y, feat):
    """Component plus residual of y on x with feature intercepts."""
    levels = np.unique(feat)
    X = np.column_stack([np.ones(len(y)), x] + [(feat == lev).astype(float) for lev in levels[1:]])
    beta = np.linalg.lstsq(X, y, rcond=None)[0]
    return y.mean() + beta[1] * (x - x.mean()) + (y - X @ beta)


def boot_bins(x, y, cluster, edges, nmin, feat=None):
    """Binned points with 95% cluster-bootstrap intervals: positions, estimates, lower and upper errors. With feat, the
    estimates are the component plus residual of a fit with feature intercepts, refitted in every resample."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    feat = None if feat is None else np.asarray(feat)

    def est(i):
        yi = y[i] if feat is None else adjust(x[i], y[i], feat[i])
        return bin_means(x[i], yi, edges, 1)[1]
    xs, ps = bin_means(x, y if feat is None else adjust(x, y, feat), edges, nmin)
    cl = np.unique(np.asarray(cluster), return_inverse=True)[1]
    order = np.argsort(cl, kind='stable')
    members = np.split(order, np.cumsum(np.bincount(cl))[:-1])
    bs = np.array([est(np.concatenate([members[c] for c in RNG.integers(0, len(members), len(members))])) for _ in range(NB)])
    lo, hi = np.nanpercentile(bs, 2.5, axis=0), np.nanpercentile(bs, 97.5, axis=0)
    ok = ~np.isnan(ps)
    return xs[ok], ps[ok], (ps - lo)[ok], (hi - ps)[ok]


def first_uses(keep):
    """The first uses of Fig. 2c (share of form A on the page, took A), with the agent and the page of each."""
    from conventions import exposure, sequence
    ds = Dataset()
    label = [r['label'] for r in ds.revs]
    page = [r['page_id'] for r in ds.revs]
    x, y, ag, pg = [], [], [], []
    for name in keep:
        idx, form = sequence(ds.revs, name)
        _, share_page = exposure(idx, form, label, page)
        seen = set()
        for k in range(len(idx)):
            h = label[idx[k]]
            if h not in seen and not np.isnan(share_page[k]):
                x.append(share_page[k]); y.append(float(form[k] == 0)); ag.append(h); pg.append(page[idx[k]])
            seen.add(h)
    return np.array(x), np.array(y), ag, pg


def at_record(xr, xs, ps, elo, ehi):
    """A model's binned curve evaluated at the record's bin positions, by linear interpolation between
    the model's own bins (estimates and error bars alike). A record position outside the range of the
    model's bins is drawn at the model's own end bin, so that nothing is extrapolated."""
    xs = np.asarray(xs, float)
    xr = np.clip(xr, xs.min(), xs.max())
    return (xr, np.interp(xr, xs, ps), np.interp(xr, xs, elo), np.interp(xr, xs, ehi))


def draw(ax, xs, ps, lo, hi, who, color, dx):
    """The record as filled points; a model as a thin line with small points."""
    xs = np.asarray(xs) + OFFSET[who] * dx
    if who == 'record':
        ax.errorbar(xs, ps, yerr=[lo, hi], fmt='o', color=INK, ms=3.6, lw=1.0, capsize=0, zorder=5)
    else:
        ax.errorbar(xs, ps, yerr=[lo, hi], fmt='o', color=color, ms=3.0, elinewidth=0.8, capsize=0,
                    alpha=0.95, zorder=4)


def main(MODELS=MODELS, name='fig2_wild_lab'):
    use()
    say = Report(f'Figure 2 ({name})')
    names_cache = load_cache('names.pkl')
    features = [r['name'] for r in names_cache['pieces'] if r['cls'] == 'generic'] + ['date']
    keep = load_cache('forms.pkl')['keep']
    lab = {m: lab_records(m, features, keep) for m, _, _ in MODELS}

    fig, axes = plt.subplots(1, 3, figsize=(7.1, 2.3))
    plt.subplots_adjust(wspace=0.55)

    # (a) where to write
    ax = axes[0]
    panel(ax, 'a')
    own = load_cache('pages.pkl')['own']
    xs, ps, lo, hi = boot_bins(own['x'], own['y'], own['handle'], np.array([a for a, _ in PAGE_BINS] + [PAGE_BINS[-1][1]]), 20)
    xr = xs
    draw(ax, xs, ps, lo, hi, 'record', INK, 0.012)
    say(f'(a) record: slope within the append {own["slope"]:.2f} +- {1.96 * own["se"]:.2f} '
        f'(n={own["counts"]["used"]} appends, {len(own["x"])} candidates)')
    say('    ' + ', '.join(f'share {x:.2f}: {p:.2f}' for x, p in zip(xs, ps)))
    for m, col, _ in MODELS:
        x, y, tid = (np.array(v) for v in zip(*lab[m][0]))
        x, y = x.astype(float), y.astype(float)
        xs, ps, lo, hi = boot_bins(x, y, tid, np.array([a for a, _ in PAGE_BINS] + [PAGE_BINS[-1][1]]), 20)
        draw(ax, *at_record(xr, xs, ps, lo, hi), m, col, 0.012)
        b, se = within_slope(x, y, tid, tid)
        say(f'(a) {m}: slope within the trial {b:.2f} +- {1.96 * se:.2f} (n={len(np.unique(tid))} choices of a page of the '
            f'own task, {len(y)} candidates)')
    ax.plot([0, 1], [0, 1], color=GREY, lw=0.6, ls='--')
    ax.set(xlim=(-0.03, 1.03), ylim=(-0.03, 1.03), xlabel='page’s share of\nthe task’s feed lines', ylabel='P(write there)')

    # (b) how to sign
    ax = axes[1]
    panel(ax, 'b')
    r = names_cache['records']
    m = ~np.isnan(r['view'])
    xs, ps, lo, hi = boot_bins(r['view'][m], r['y'][m], r['handle'][m], np.array(NAME_EDGES), 25, feat=r['feature'][m])
    xr = xs
    draw(ax, xs, ps, lo, hi, 'record', INK, 0.012)
    b, se, _ = fit([r['view'][m]], r['y'][m], (r['feature'][m],), cluster=r['handle'][m])
    say(f'(b) record: slope {b[0]:.2f} +- {1.96 * se[0]:.2f} (n={m.sum()} newcomer-feature records)')
    for mod, col, _ in MODELS:
        x, y, f, tid = (np.array(v) for v in zip(*lab[mod][1]))
        x, y = x.astype(float), y.astype(float)
        xs, ps, lo, hi = boot_bins(x, y, tid, np.array(NAME_EDGES), 25, feat=f)
        draw(ax, *at_record(xr, xs, ps, lo, hi), mod, col, 0.012)
        b, se, _ = fit([x], y, (f,), cluster=tid)
        say(f'(b) {mod}: slope {b[0]:.2f} +- {1.96 * se[0]:.2f} (n={len(np.unique(tid))} names)')
    ax.plot([0, 1], [0, 1], color=GREY, lw=0.6, ls='--')
    ax.set(xlim=(-0.03, 1.03), ylim=(-0.03, 1.03), xlabel='share of same-task agents\nwith the feature', ylabel='P(name has the feature)')

    # (c) how to write
    ax = axes[2]
    panel(ax, 'c')
    by_class = load_cache('forms.pkl')['by_class']
    pooled = np.vstack([by_class[c] for c in ('coined', 'semantic', 'habit')])
    fx, fy, _, fp = first_uses(keep)
    assert len(fx) == len(pooled) and np.isclose(fx.sum(), pooled[:, 0].sum()), (len(fx), len(pooled))
    xs, ps, lo, hi = boot_bins(fx, fy, fp, FORM_EDGES, 10)        # resampling pages, as the slope of Extended Data Table 1
    xr = xs
    draw(ax, xs, ps, lo, hi, 'record', INK, 0.012)
    b, se, _ = fit([pooled[:, 0]], pooled[:, 1])
    say(f'(c) record: slope {b[0]:.2f} +- {1.96 * se[0]:.2f} (n={len(pooled)} first uses)')
    for mod, col, _ in MODELS:
        x, y, conv, tid = (np.array(v) for v in zip(*lab[mod][2]))
        x, y = x.astype(float), y.astype(float)
        xs, ps, lo, hi = boot_bins(x, y, tid, FORM_EDGES, 10)
        draw(ax, *at_record(xr, xs, ps, lo, hi), mod, col, 0.012)
        b, se, _ = fit([x], y, cluster=tid)
        say(f'(c) {mod}: slope {b[0]:.2f} +- {1.96 * se[0]:.2f} (n={len(y)} uses in {len(np.unique(tid))} notes, '
            f'{len(np.unique(conv))} conventions)')
    ax.plot([0, 1], [0, 1], color=GREY, lw=0.6, ls='--')
    ax.set(xlim=(-0.03, 1.03), ylim=(-0.03, 1.03), xlabel='share of the form\non the page', ylabel='P(first use takes the form)')

    # one legend for the figure
    handles = [axes[0].errorbar([], [], yerr=[], fmt='o', color=INK, ms=3.6, capsize=0, label='data')]
    handles += [axes[0].errorbar([], [], yerr=[], fmt='o', color=c, ms=3.0, capsize=0,
                                 label=lab_) for _, c, lab_ in MODELS]
    handles += axes[0].plot([], [], color=GREY, lw=0.6, ls='--', label='proportional')
    if len(MODELS) > 2:   # the Supplementary version: the legend below the panels
        fig.legend(handles=handles, frameon=False, fontsize=6.0, loc='upper center', ncol=4, bbox_to_anchor=(0.5, -0.1),
                   handlelength=1.6)
    else:
        axes[0].legend(handles=handles, frameon=False, fontsize=5.4, loc='upper left', handlelength=1.6)
    save(fig, name)
    say.write()


if __name__ == '__main__':
    main()
    # Supplementary Information: every laboratory model with stored replies
    main(tuple((m, c, lab) for m, lab, c, _ in LAB_MODELS if os.path.exists(os.path.join(LAB, f'replies_{m}.jsonl'))),
         'ed_copying_models')
