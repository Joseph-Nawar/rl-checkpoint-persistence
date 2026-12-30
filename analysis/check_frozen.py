"""Check frozen protocols, code and confirmatory data against the hashes recorded during the study."""
import hashlib, os, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
P = lambda *a: os.path.join(ROOT, *a)
sha = lambda b: hashlib.sha256(b).hexdigest()
bad = n = 0


def check(label, data, expected):
    global bad, n
    ok = sha(data) == expected; n += 1; bad += not ok
    print('ok  ' if ok else 'FAIL', label)


def hashes(path):
    return [l.split(None, 1) for l in open(P(*path)).read().splitlines() if len(l.split()[0]) == 64]


for path, folder in ((('experiments', 'v2', 'frozen_hashes.txt'), 'v2'), (('experiments', 'stageA', 'stageA_hashes.txt'), 'stageA'), (('experiments', 'stageA', 'frozen_hashes.txt'), 'stageA'),
                     (('experiments', 'persistence', 'frozen_hashes.txt'), 'persistence'), (('experiments', 'persistence', 'results_hashes.txt'), 'persistence')):
    for value, name in hashes(path):
        name = name.strip(); base = os.path.basename(name)
        if name == 'RL_FATE_PROTOCOL.md':        # frozen before the log of additions was appended
            data = open(P('protocols', name), 'rb').read().split(b'## Log of additions')[0].rstrip() + b'\n'
        elif name.endswith('.md'):
            data = open(P('protocols', name), 'rb').read()
        elif folder == 'v2' and base == 'fate.py':   # later gained one optional setting; the frozen version is kept separately
            data = open(P('experiments', 'v2', 'fate_frozen.py'), 'rb').read()
        else:
            data = open(P('experiments', folder, name if folder == 'persistence' else base), 'rb').read()
        check(f'{folder}: {name}', data, value)
print(f'{n - bad} of {n} match'); sys.exit(bad > 0)
