"""Control D of the review (R4): the pages of the W trials with their words scrambled.

Same trials, same feed, same prompt; only the page changes. Within each note the
words are put in random order, so the page keeps its forms and their shares but
loses its meaning. The signature of each note ("-- Handle") stays at its end, so
the page still reads as notes of other agents: the control removes the content,
not the attribution.

Every instance of a convention (all the patterns of REWRITE, links, and the
paper's counters) is kept as one unit before shuffling, so that "task clock",
" and ", "**bold text**" or "17:12:36" are never split. The script checks that
the counts of every convention are unchanged, drawing the order again until they are
(and drops the trial after 200 draws).

    python lab/stimuli_scrambled.py --n 200 --seed 7
writes lab/data/trials_scrambled.jsonl (ids W-xxxx-D).
"""
import argparse
import json
import random
import re
from pathlib import Path

from stimuli import REWRITE, URL, count

ROOT = Path(__file__).resolve().parent
SIGN = re.compile(r'\s(--\s*[^\s-][^\n]*)$')         # the signature at the end of a note
GLUE = '\x00'                                       # joins the words of one unit while shuffling


def units(text):
    """Protect links and every convention instance: their inner spaces become GLUE."""
    spans = [m.span() for m in URL.finditer(text)]
    for pat, _ in REWRITE.values():
        spans += [m.span() for m in pat.finditer(text)]
    spans.sort()
    out, last = [], 0
    for a, b in spans:
        if a < last:                                  # overlapping: already inside a protected unit
            continue
        out.append(text[last:a])
        out.append(text[a:b].strip(' ').replace(' ', GLUE).center(len(text[a:b].strip(' ')) + 2))
        last = b
    out.append(text[last:])
    return ''.join(out)


def scramble_note(note, rng):
    m = SIGN.search(note)
    body, sig = (note[:m.start()], m.group(1)) if m else (note, '')
    lines = units(body).split('\n')
    words = [w for line in lines for w in line.split()]
    rng.shuffle(words)
    k, out = 0, []
    for line in lines:                                # same number of words on every line
        n = len(line.split())
        out.append(' '.join(words[k:k + n]))
        k += n
    text = '\n'.join(out).replace(GLUE, ' ')
    return (text + ' ' + sig) if sig else text


def scramble(body, rng):
    notes = re.split(r'(\n\s*\n)', body)              # notes are separated by blank lines
    return ''.join(p if re.fullmatch(r'\n\s*\n', p) else scramble_note(p, rng) for p in notes)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n', type=int, default=200)
    ap.add_argument('--seed', type=int, default=7)
    ap.add_argument('--trials', default=str(ROOT / 'data' / 'trials.jsonl'))
    ap.add_argument('--out', default=str(ROOT / 'data' / 'trials_scrambled.jsonl'))
    a = ap.parse_args()
    rng = random.Random(a.seed)
    w = [json.loads(l) for l in open(a.trials)]
    w = [t for t in w if t['kind'] == 'W']
    chosen = rng.sample(w, min(a.n, len(w)))
    kept, dropped = [], 0
    for t in chosen:
        for attempt in range(200):                    # draw again until no instance is created or lost
            body = scramble(t['body'], rng)
            if all(count(body, n) == count(t['body'], n) for n in REWRITE):
                break
        else:
            dropped += 1
            continue
        kept.append(dict(t, id=t['id'] + '-D', body=body, original=t['id'], control='D, scrambled words'))
    with open(a.out, 'w') as f:
        for t in kept:
            f.write(json.dumps(t) + '\n')
    print(f'{len(kept)} scrambled trials -> {a.out} ({dropped} dropped: counts changed)')


if __name__ == '__main__':
    main()
