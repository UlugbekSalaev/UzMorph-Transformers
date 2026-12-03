"""Check that the uzmorph-net package gives the paper's evaluation on the Gold test split of the bundled model.

    python verification/verify_package.py            # seed 17, the split of the bundled checkpoint

The script rebuilds the split with data/scientific_data.py, analyses the test sentences with the installed
package (or the uzmorphnet folder of this repository) and computes the metrics of evaluate_ai_ready.py:
Strict Bundle Exact Match over all output heads, Active-Feature Exact Match, lemma exact match, Gold-training-OOV
and seen Strict EM. It also checks that the network code in uzmorphnet/model is the code in model/.
"""
import argparse
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from config import cfg  # noqa: E402
from data.dataset import MorphDataset  # noqa: E402
from data.scientific_data import prepare_scientific_data  # noqa: E402
from uzmorphnet import UzMorphNet  # noqa: E402


def same_code():
    """model/*.py and uzmorphnet/model/*.py differ only in the import lines of model.py."""
    ok = True
    for name in sorted(os.listdir(os.path.join(ROOT, 'model'))):
        if not name.endswith('.py') or name == '__init__.py':
            continue
        a = open(os.path.join(ROOT, 'model', name), encoding='utf-8').read().replace('from model.', 'from .')
        b = open(os.path.join(ROOT, 'uzmorphnet', 'model', name), encoding='utf-8').read()
        same = a.replace('\r\n', '\n') == b.replace('\r\n', '\n')
        ok &= same
        print(f'  model/{name:22s} {"same" if same else "DIFFERENT"}')
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seed', type=int, default=17)
    args = ap.parse_args()

    print('network code:')
    code_ok = same_code()
    analyzer = UzMorphNet(device='cpu')
    data = prepare_scientific_data(cfg, args.seed)
    test = data['test']
    vocabs = analyzer.label_vocabs
    ds = MorphDataset(test, vocabs)
    train_forms = {t['form'].lower() for s in data['gold_train'] for t in s['tokens']}

    tasks = analyzer.tasks  # tasks with an output head (Degree, Question, Copula, Polite have no positive Gold label)
    preds = analyzer.predict_labels([[t['form'] for t in s['tokens']] for s in test])
    strict, active, lemma, oov, seen = [], [], [], [], []
    for k, sent in enumerate(test):
        item = ds[k]
        for j, tok in enumerate(sent['tokens'][:len(preds[k])]):
            p = preds[k][j]
            gold = {task: item[task][j] for task in tasks}
            pid = {task: vocabs[task].get(p[task], 1) for task in tasks}
            s_ok = all(pid[t] == gold[t] for t in tasks)
            a_ok = all(pid[t] == gold[t] for t in tasks if gold[t] != 1)
            strict.append(s_ok)
            active.append(a_ok)
            # as in evaluate_ai_ready.py: the reference lemma is read through the character vocabulary
            ref = ''.join(c for c in tok['lemma'][:50] if c in vocabs['char'])
            lemma.append(p['lemma'] == ref)
            (seen if tok['form'].lower() in train_forms else oov).append(s_ok)

    def pct(x):
        return 100 * sum(x) / max(1, len(x))

    print(f'seed {args.seed}: {len(test)} test sentences, {len(strict)} tokens ({len(oov)} Gold-training-OOV)')
    print(f'  Strict Bundle Exact Match   {pct(strict):6.2f}')
    print(f'  Active-Feature Exact Match  {pct(active):6.2f}')
    print(f'  Lemma Exact Match           {pct(lemma):6.2f}')
    print(f'  OOV Strict EM               {pct(oov):6.2f}')
    print(f'  Seen Strict EM              {pct(seen):6.2f}')
    stored = analyzer.info.get('test_metrics', {})
    if stored and analyzer.info.get('seed') == args.seed:
        print('  values stored in the checkpoint by run_ai_experiments.py: '
              f"strict {stored.get('strict_bundle_exact_match', float('nan')):.2f}, "
              f"active {stored.get('active_feature_exact_match', float('nan')):.2f}, "
              f"lemma {stored.get('lemma_exact_match', float('nan')):.2f}")
    print('network code check:', 'OK' if code_ok else 'DIFFERENT')


if __name__ == '__main__':
    main()
