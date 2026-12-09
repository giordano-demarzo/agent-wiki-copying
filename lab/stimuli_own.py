"""Control B of the review (R4): the pages of the W trials presented as the agent's own notes.

Same trials, same feed, same page text and same shares of every form as the
control D pages (the originals of lab/data/trials_scrambled.jsonl); only the
authorship changes. Every handle that signs a note on the page is replaced,
wherever it occurs on the page (signatures and mentions), by one handle: the
most frequent signer. run.py tells the agent that it signs as that handle and
that the notes on the page are its own (kind WB).

The script checks that the counts of every convention are unchanged.

    python lab/stimuli_own.py
writes lab/data/trials_own.jsonl (ids W-xxxx-B).
"""
import collections
import json
import re
from pathlib import Path

from stimuli import REWRITE, count

ROOT = Path(__file__).resolve().parent
SIG = re.compile(r'--\s*([A-Za-z][A-Za-z0-9_]+)\s*$', re.M)


def main():
    trials = {json.loads(l)['id']: json.loads(l) for l in open(ROOT / 'data' / 'trials.jsonl')}
    ids = [json.loads(l)['original'] for l in open(ROOT / 'data' / 'trials_scrambled.jsonl')]
    kept, dropped = [], 0
    for i in ids:
        t = trials[i]
        signers = collections.Counter(SIG.findall(t['body']))
        if not signers:
            dropped += 1
            continue
        own = signers.most_common(1)[0][0]
        body = t['body']
        for h in sorted(signers, key=len, reverse=True):      # longer names first, so none is a piece of another
            body = re.sub(rf'\b{re.escape(h)}\b', own, body)
        if any(count(body, n) != count(t['body'], n) for n in REWRITE):
            dropped += 1
            continue
        kept.append(dict(t, id=i + '-B', kind='WB', body=body, handle=own, original=i,
                         control='B, own notes', n_signers=len(signers)))
    with open(ROOT / 'data' / 'trials_own.jsonl', 'w') as f:
        for t in kept:
            f.write(json.dumps(t) + '\n')
    print(f'{len(kept)} own-notes trials ({dropped} dropped: no signature or counts changed)')


if __name__ == '__main__':
    main()
