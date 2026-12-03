"""Copy a checkpoint written by run_ai_experiments.py into the format of the uzmorph-net package.

    python verification/export_package_checkpoint.py \
        results/ai_ready/curriculum/full/seed_17/best.pt uzmorphnet/checkpoints/uzmorph_net_full_seed17.pt

The package file holds the network weights, the label, character and token vocabularies, the model settings of
config.py and the test metrics of the run. The buffers of the grammatical compatibility regularizer are left out,
because the regularizer is used only in training. Everything is stored as tensors and plain Python values, so the
file can be read with torch.load(..., weights_only=True).
"""
import json
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import cfg  # noqa: E402

CONFIG_KEYS = ['char_embed_dim', 'cnn_filters', 'cnn_kernels', 'dropout', 'token_embed_dim', 'd_model', 'n_heads',
               'd_ff', 'n_layers', 'alpha_cons', 'beta_align']


def main(src, dst):
    ck = torch.load(src, map_location='cpu', weights_only=False)
    state = {k: v for k, v in ck['model_state_dict'].items() if not k.startswith('consistency_regularizer.')}
    run_dir = os.path.dirname(src)
    metrics_path = os.path.join(run_dir, 'metrics.json')
    metrics = json.load(open(metrics_path, encoding='utf-8')) if os.path.exists(metrics_path) else {}
    out = {
        'model_state_dict': state,
        'label_vocabs': ck['label_vocabs'],
        'config': {k: getattr(cfg, k) for k in CONFIG_KEYS},
        'info': {
            'paper': 'Adaptive Context-Morphology Gating and Grammatical Constraints for Neural Morphological '
                     'Analysis of Uzbek (AI, MDPI, 2026)',
            'variant': metrics.get('variant', 'full'),
            'regime': metrics.get('regime', 'curriculum'),
            'seed': int(ck.get('seed', metrics.get('seed', -1))),
            'training_command': 'python run_ai_experiments.py --seeds 17 --variants full --regime curriculum '
                                '--pretrain_epochs 5 --epochs 35',
            'test_metrics': {k: v for k, v in metrics.items() if isinstance(v, (int, float)) and v is not None},
            'torch_version': str(torch.__version__),
        },
    }
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    torch.save(out, dst)
    back = torch.load(dst, map_location='cpu', weights_only=True)  # the package reads it this way
    n = sum(t.numel() for t in back['model_state_dict'].values())
    print(f'saved {dst}: {os.path.getsize(dst) / 1e6:.1f} MB, {n:,} values, seed {back["info"]["seed"]}')


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
