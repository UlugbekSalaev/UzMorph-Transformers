"""uzmorph-net (UzMorphNet): joint POS tagging, morphological feature prediction and lemmatization for Uzbek.

Model of the paper: O. Yusupov, U. Salaev, A. Babayarov, Sh. Kholikulov, "Adaptive Context-Morphology Gating
and Grammatical Constraints for Neural Morphological Analysis of Uzbek", AI (MDPI), 2026 (accepted).

    from uzmorphnet import UzMorphNet
    analyzer = UzMorphNet()
    analyzer.print_result("Bolalar maktabga ketishdi.")
"""
__version__ = '0.2.0'

from .analyzer import DEFAULT_CHECKPOINT, UzMorphNet, split_sentences, tokenize  # noqa: E402

__all__ = ['UzMorphNet', 'tokenize', 'split_sentences', 'DEFAULT_CHECKPOINT', '__version__']
