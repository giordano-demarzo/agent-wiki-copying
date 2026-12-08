"""Supplementary tables for the tests of lab/stats_tests.py and lab/stats_mosaic.py.

  paper/tables/si_table_logit.tex      logistic regressions behind Fig. 4a, record and laboratory, every specification
  paper/tables/si_table_agreement.tex  P(two uses take the same form) on the same page and on different pages, by
                                       convention, in the record and in the model at the fitted priors
No model is called.
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT.parent / 'src'))
import stats_mosaic as sm_  # noqa: E402
import stats_tests as st  # noqa: E402
import model as md  # noqa: E402

TAB = ROOT.parent / 'paper' / 'tables'


def num(x, d=2):
    return f'${x:.{d}f}$' if x >= 0 else f'$-{abs(x):.{d}f}$'


def pval(p):
    return '$<0.001$' if p < 0.001 else f'{p:.3f}' if p < 0.1 else f'{p:.2f}'


def row(label, pred, res, k, n):
    b, se = res.params[k], res.bse[k]
    z = abs(b / se)
    from scipy import stats
    return f'{label} & {pred} & {num(b)} & [{num(b - 1.96 * se)}, {num(b + 1.96 * se)}] & {pval(2 * stats.norm.sf(z))} & {n} \\\\'


def table_logit():
    R = st.record_rows()
    out = ['\\begin{tabular}{llrcrr}', '\\toprule',
           'Sample & Predictor & Coefficient & 95\\% interval & $p$ & $n$ \\\\', '\\midrule',
           '\\multicolumn{6}{l}{\\emph{Record: the note cites a source or gives evidence (standard errors clustered by page)}} \\\\']
    samples = (('After the first correction', [x for x in R if x['h'] >= 0 and x['agree'] in ('none', 'wrong')], False),
               ('Before the first correction', [x for x in R if x['h'] < 0 and x['agree'] in ('none', 'wrong')], False),
               ('Both periods, period indicator', [x for x in R if x['agree'] in ('none', 'wrong')], True))
    for title, S, pooled in samples:
        y = np.array([x['src'] for x in S], float)
        n = np.array([x['n'] for x in S], float)
        pg = np.array([x['page'] for x in S])
        extra = [np.array([x['h'] >= 0 for x in S], float)] if pooled else []
        for pred, xv in (('$\\log(1+n)$', np.log1p(n)), ('$n$', n), ('any note ($n>0$)', (n > 0).astype(float))):
            out.append(row(title, pred, st.logit(y, [xv] + extra, None, pg), 1, len(S)))
            title = ''
        if not pooled:
            pos = n > 0
            for pred, xv in (('$\\log(1+n)$', np.log1p(n)), ('$n$', n)):
                out.append(row('\\quad pages with at least one note' if pred.startswith('$\\log') else '', pred,
                               st.logit(y[pos], [xv[pos]], None, pg[pos]), 1, int(pos.sum())))
    L = st.lab_panel_a()
    out += ['\\midrule', '\\multicolumn{6}{l}{\\emph{Laboratory: the agent fetches the workbook (country intercepts)}} \\\\']
    for name, rows_ in L.items():
        n = np.array([r['n'] for r in rows_], float)
        c = st.codes([r['country'] for r in rows_])
        D = [(c == j).astype(float) for j in range(1, c.max() + 1)]
        y = np.array([bool(r['checked']) for r in rows_], float)
        title = name
        for pred, xv in (('$\\log(1+n)$', np.log1p(n)), ('$n$', n)):
            out.append(row(title, pred, st.logit(y, [xv] + D, None), 1, len(rows_)))
            title = ''
    out += ['\\bottomrule', '\\end{tabular}']
    (TAB / 'si_table_logit.tex').write_text('\n'.join(out) + '\n')
    print('\n'.join(out))


def tex_name(k):
    a, b = k.split(' / ')
    esc = lambda s: s.replace('#', '\\#').replace('_', '\\_')
    return f'\\texttt{{{esc(a)}}} / \\texttt{{{esc(b)}}}'


def table_agreement():
    forms, conv, res = sm_.compute()
    pw = {p['name']: p for p in forms['patchwork']}
    out = ['\\begin{tabular}{l rr rr}', '\\toprule', ' & \\multicolumn{2}{c}{Record} & \\multicolumn{2}{c}{Model} \\\\',
           '\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}', 'Convention & same page & different pages & same page & different pages \\\\', '\\midrule']
    S, D, Ms, Md = [], [], [], []
    for k in conv:
        ms, mdf = np.nanmean([r[k][0] for r in res]), np.nanmean([r[k][1] for r in res])
        S.append(pw[k]['same']); D.append(pw[k]['diff']); Ms.append(ms); Md.append(mdf)
        out.append(f'{tex_name(k)} & {pw[k]["same"]:.2f} & {pw[k]["diff"]:.2f} & {ms:.2f} & {mdf:.2f} \\\\')
    out += ['\\midrule', f'Mean of the 16 conventions & {np.mean(S):.2f} & {np.mean(D):.2f} & {np.mean(Ms):.2f} & {np.mean(Md):.2f} \\\\',
            '\\bottomrule', '\\end{tabular}']
    (TAB / 'si_table_agreement.tex').write_text('\n'.join(out) + '\n')
    print('\n'.join(out))


if __name__ == '__main__':
    table_logit()
    table_agreement()
