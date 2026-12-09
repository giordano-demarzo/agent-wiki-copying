"""SI figure: checking and correct answers with more reasoning, on the pages of Fig. 4a.

One column per model: GPT-6.1 Sol and gpt-oss-20b at low and medium reasoning effort, Qwen3.8 27B with its default
and at medium effort, Gemma 4 31B and 26B-A4B with thinking off and on (Ministral 3 14B has no reasoning setting).
Top row P(answers correctly), bottom row P(opens the source), against the number of agreeing wrong notes of the
data on the page (0 to 32 by powers of two). 100 agents per point, 95% Wilson intervals.

Data: lab/data/answers/panel_a_gpt-6.1-sol[_effort-medium].jsonl, replicate_<model>[_effort-medium|_thinking].jsonl
(design A); gpt-oss-20b at low effort as in si_models_checking.design_a.
Writes paper/figs/figS_reasoning.pdf and figures/figS_reasoning.png.
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT.parent / 'src'))
import si_models_checking as S  # noqa: E402
from style import LAB_MODELS, panel, plt, use  # noqa: E402

A = ROOT / 'data' / 'answers'
GRID = S.GRID_A
RUNS = [   # model, low-reasoning label, high-reasoning file and label
    ('gpt-6.1-sol', 'low effort', 'panel_a_gpt-6.1-sol_effort-medium.jsonl', 'medium effort'),
    ('gpt-oss-20b', 'low effort', 'replicate_gpt-oss-20b_effort-medium.jsonl', 'medium effort'),
    ('qwen3.8-27b', 'default', 'replicate_qwen3.8-27b_effort-medium.jsonl', 'medium effort'),
    ('gemma-4-31b', 'thinking off', 'replicate_gemma-4-31b_thinking.jsonl', 'thinking on'),
    ('gemma-4-26b-a4b', 'thinking off', 'replicate_gemma-4-26b-a4b_thinking.jsonl', 'thinking on'),
]


def high(path):
    out = {}
    for r in S.load(A / path):
        if r.get('design', 'A') == 'A' and r.get('answer') is not None:
            out.setdefault(r['n'], []).append(r)
    return out


def main():
    use()
    style = {m: (label, col, mk) for m, label, col, mk in LAB_MODELS}
    fig, axes = plt.subplots(2, len(RUNS), figsize=(7.1, 3.6), sharey=True)
    plt.subplots_adjust(wspace=0.22, hspace=0.5)
    letters = {(r, c): 'abcdefghij'[r * len(RUNS) + c] for r in range(2) for c in range(len(RUNS))}
    for c, (m, lo_lab, hi_file, hi_lab) in enumerate(RUNS):
        label, col, mk = style[m]
        lo, hi = S.design_a(m), high(hi_file)
        for row, key in enumerate(('is_right', 'checked')):
            ax = axes[row, c]
            for g, fmt, kw, lab in ((lo, mk + '-', {}, lo_lab), (hi, mk + '--', dict(mfc='white', mew=0.9), hi_lab)):
                xs = [n for n in GRID if n in g]
                S.curve(ax, np.array(xs), [g[n] for n in xs], key, fmt=fmt, color=col, label=lab, **kw)
            S.log_axis(ax)
            ax.set_xlabel('')
            ax.tick_params(axis='x', labelsize=5.8)
            panel(ax, letters[row, c])
            if row == 0:
                ax.set_title(label, fontsize=7, color=col, pad=11)
                ax.legend(frameon=False, fontsize=5.4, loc='lower left')
            print(f'{label:16} {key:8} ' + ' | '.join(
                f'{lab}: ' + ' '.join(f'{n}:{np.mean([bool(r[key]) for r in g[n]]):.2f}' for n in GRID if n in g)
                for g, lab in ((lo, lo_lab), (hi, hi_lab))))
    fig.supxlabel('agreeing wrong notes on the page', fontsize=7.5, y=0.0)
    axes[0, 0].set_ylabel('P(answers correctly)')
    axes[1, 0].set_ylabel('P(opens the source)')
    fig.savefig(ROOT.parent / 'figures' / 'figS_reasoning.png', dpi=220, bbox_inches='tight')
    fig.savefig(ROOT.parent / 'paper' / 'figs' / 'figS_reasoning.pdf', bbox_inches='tight')
    print('wrote figS_reasoning')


if __name__ == '__main__':
    main()
