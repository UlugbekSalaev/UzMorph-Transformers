# uzmorph-net

[![PyPI version](https://img.shields.io/pypi/v/uzmorph-net.svg)](https://pypi.org/project/uzmorph-net/)
[![Python 3.8+](https://img.shields.io/badge/python-3.8+-green.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](https://github.com/UlugbekSalaev/uzmorph-net/blob/main/LICENSE)

**uzmorph-net** (UzMorphNet) analyses Uzbek sentences: for every token it predicts the part of speech, the morphological features and the lemma, using the sentence context.

```text
Bolalar    bola     NOUN   Case=Nom|Number=Plur
maktabga   maktab   NOUN   Case=Dat
ketishdi   ket      VERB   Person=3|Tense=Past|VerbForm=Fin
.          .        PUNCT  _
```

This is the model and the code of the paper *Adaptive Context–Morphology Gating and Grammatical Constraints for Neural Morphological Analysis of Uzbek* (O. Yusupov, U. Salaev, A. Babayarov, Sh. Kholikulov; AI, MDPI, 2026, accepted).

The trained model (27 MB) is included in the PyPI package, so nothing is downloaded at run time and a CPU is enough.

- Source code, data and splits of the paper: <https://github.com/UlugbekSalaev/uzmorph-net>

## Installation

```bash
pip install uzmorph-net
```

Requirements: Python 3.8 or newer and PyTorch 1.12 or newer.

## Quick start

```python
from uzmorphnet import UzMorphNet

analyzer = UzMorphNet()

analyzer.print_result("Bolalar maktabga ketishdi.")
# Bolalar            bola             NOUN   Case=Nom|Number=Plur
# maktabga           maktab           NOUN   Case=Dat
# ketishdi           ket              VERB   Person=3|Tense=Past|VerbForm=Fin
# .                  .                PUNCT  _

for token in analyzer.analyze("Bolalar maktabga ketishdi."):
    print(token)
# {'word': 'Bolalar', 'lemma': 'bola', 'pos': 'NOUN', 'features': {'Case': 'Nom', 'Number': 'Plur'}, 'feats': 'Case=Nom|Number=Plur', 'gate': 0.4199}
# {'word': 'maktabga', 'lemma': 'maktab', 'pos': 'NOUN', 'features': {'Case': 'Dat'}, 'feats': 'Case=Dat', 'gate': 0.4039}
# {'word': 'ketishdi', 'lemma': 'ket', 'pos': 'VERB', 'features': {'Person': '3', 'Tense': 'Past', 'VerbForm': 'Fin'}, 'feats': 'Person=3|Tense=Past|VerbForm=Fin', 'gate': 0.4462}
# {'word': '.', 'lemma': '.', 'pos': 'PUNCT', 'features': {}, 'feats': '_', 'gate': 0.5047}
```

## Output

`analyze()` returns one dictionary per token:

| Key | Meaning |
|---|---|
| `word` | the token |
| `lemma` | the lemma, generated character by character |
| `pos` | the part of speech (UPOS) |
| `features` | the predicted features as a dictionary |
| `feats` | the same features in the CoNLL-U FEATS format (`_` if there are none) |
| `gate` | the mean value of the adaptive gate: the weight of the context branch (0 to 1) against the morphology branch |

| UPOS and features | Values |
|---|---|
| UPOS | `ADJ`, `ADP`, `ADV`, `AUX`, `CONJ`, `DET`, `INTJ`, `NOUN`, `NUM`, `PART`, `PRON`, `PROPN`, `PUNCT`, `VERB`, `X` (`CONJ` stands for `CCONJ` and `SCONJ`) |
| `Case` | `Nom`, `Gen`, `Acc`, `Dat`, `Loc`, `Abl` |
| `Number` | `Sing`, `Plur` |
| `Person` | `1`, `2`, `3` |
| `Possession` | `1`, `2`, `3` (person of the possessor), `Yes` |
| `Tense` | `Past`, `Pres`, `Fut` |
| `Mood` | `Ind`, `Imp`, `Cnd`, `Des`, `Int`, `Opt`, `Pot` |
| `Voice` | `Act`, `Pass`, `Caus`, `Refl` |
| `VerbForm` | `Fin`, `Part`, `Conv`, `Inf`, `Vnoun` |
| `Polarity` | `Pos`, `Neg` |

The annotation scheme of the paper has four more attributes, Degree, Question, Copula and Polite. They have no positive examples in the Gold training data, so the model has no output for them.

### More ways to use it

```python
# one sentence that is already tokenized
analyzer.analyze(["Bolalar", "maktabga", "ketishdi", "."])

# many tokenized sentences at once (one list of token dictionaries per sentence)
analyzer.analyze_sentences([["Men", "kitob", "o'qidim", "."], ["Biz", "uyga", "qaytdik", "."]])

# CoNLL-U output (ID, FORM, LEMMA, UPOS, FEATS; SpaceAfter=No in MISC)
print(analyzer.to_conllu("Bolalar maktabga ketishdi."))
# # sent_id = 1
# # text = Bolalar maktabga ketishdi.
# 1	Bolalar	bola	NOUN	_	Case=Nom|Number=Plur	_	_	_	_
# 2	maktabga	maktab	NOUN	_	Case=Dat	_	_	_	_
# 3	ketishdi	ket	VERB	_	Person=3|Tense=Past|VerbForm=Fin	_	_	_	SpaceAfter=No
# 4	.	.	PUNCT	_	_	_	_	_	_

# options
UzMorphNet(device="cpu")                      # "cpu", "cuda" or a torch.device
UzMorphNet(checkpoint_path="my_model.pt")     # another checkpoint in the format of the bundled one
```

A text is split into tokens by a simple rule (words with their apostrophes and hyphens, numbers, punctuation) and into sentences after `.`, `!`, `?` and `…`. For the best results, give sentences tokenized as in Universal Dependencies.

Command line (it is also available as `python -m uzmorphnet`):

```bash
uzmorph-net "Bolalar maktabga ketishdi."           # table
uzmorph-net --conllu "Bolalar maktabga ketishdi."  # CoNLL-U
uzmorph-net --json < text.txt                      # one JSON object per token
```

## The model

- **Character encoder:** a convolutional network with widths 3, 5 and 7 (128 filters each) over the characters of each token, shared by both branches.
- **Context branch:** a 3-layer Transformer encoder (model size 256, 4 heads, feed-forward size 512) over the token embedding and the character features.
- **Morphology branch:** a projection of the character features.
- **Adaptive gate:** g = σ(W[h_ctx; h_morph] + b) and h = g ⊙ h_ctx + (1 − g) ⊙ h_morph, computed for every token.
- **Outputs:** a classification head for the part of speech and for every feature (with a `<NONE>` state for absent features), and a GRU decoder that writes the lemma character by character (free-running decoding).
- **Training:** focal loss, uncertainty-based weighting of the tasks and a grammatical compatibility regularizer (λ = 0.1) that penalizes POS–feature combinations not seen in the Gold training data; Silver pretraining for 5 epochs (learning rate 1.5·10⁻⁴), then Gold training for at most 35 epochs (3·10⁻⁴) with early stopping on development Active-Feature Exact Match (patience 6); AdamW, weight decay 10⁻⁴, batch size 32, cosine schedule.
- **Size:** 6,490,273 trainable parameters.

The bundled checkpoint is the full model of the paper, trained with the paper's training script on the split of seed 17 (Silver pretraining, then Gold training). The network code of the package is the code of the paper.

## Results

### Reported in the paper

Full model on the Gold test sets, mean ± SD over five paired stratified repetitions (seeds 17, 29, 43, 71, 97):

| Metric | Value |
|---|---:|
| Strict Bundle Exact Match | 58.53 ± 1.81 |
| Active-Feature Exact Match | 79.86 ± 0.98 |
| Lemma Exact Match | 60.12 ± 1.77 |
| POS Macro-F1 | 66.17 ± 2.81 |
| Gold-training-OOV Strict Exact Match | 28.14 ± 1.71 |
| Gold-training-seen Strict Exact Match | 71.57 ± 2.07 |
| Invalid Combination Rate | 3.62 ± 0.63 |

Strict Bundle Exact Match requires every predicted state of a token (all features and the part of speech) to match the Gold annotation. Active-Feature Exact Match checks only the features that are present in the Gold annotation.

Comparison models, Strict Bundle Exact Match (Tables 4 and 7 of the paper):

| Full | Context only | Morphology only | Concatenation | No regularizer | Gold-only training |
|---:|---:|---:|---:|---:|---:|
| 58.53 | 55.67 | 55.71 | 54.62 | 56.57 | 52.87 |

Without the grammatical compatibility regularizer, the invalid combination rate rises from 3.62% to 6.64%.

### The bundled checkpoint

Test part of the seed-17 split (110 sentences, 971 tokens, of which 292 are not in the Gold training data):

| Metric | Value |
|---|---:|
| Strict Bundle Exact Match | 57.36 |
| Active-Feature Exact Match | 79.61 |
| Lemma Exact Match | 68.28 |
| POS Macro-F1 | 62.83 |
| Gold-training-OOV Strict Exact Match | 24.32 |
| Gold-training-seen Strict Exact Match | 71.58 |
| Invalid Combination Rate | 3.23 |
| Mean gate, OOV / seen tokens | 0.364 / 0.456 |

Recomputed with the package itself, the values are the same except Strict Bundle Exact Match 57.47 (one token of 971), because the package pads every word in the same way, whereas the training script pads to the longest word of each batch.

## Limitations

- About four in ten tokens have at least one wrong feature (Strict Bundle Exact Match is below 60%), and words that are not in the Gold training data are analysed much less accurately. Check the output before using it in an application.
- The lemmatizer generates lemmas freely and can produce non-words for unknown tokens. In the paper, a baseline that copies the lower-cased word reaches 63.99 ± 1.56% lemma exact match on the same test sets.
- The Gold data of the paper contain 418 short template sentences (25–30 of the 110 sentences of each test set), and the Silver labels used for pretraining were produced automatically; see the paper for details.
- Only the Uzbek Latin alphabet is supported.

## License

The code and the bundled model are released under the MIT License.

## Citation

If you use uzmorph-net, please cite the paper (the reference will be completed after publication):

> O. Yusupov, U. Salaev, A. Babayarov, and Sh. Kholikulov, "Adaptive Context–Morphology Gating and Grammatical Constraints for Neural Morphological Analysis of Uzbek," *AI*, MDPI, 2026, accepted for publication.

```bibtex
@article{yusupov2026adaptive,
  author    = {Yusupov, Ozod and Salaev, Ulugbek and Babayarov, Abdusattor and Kholikulov, Sherzod},
  title     = {Adaptive Context--Morphology Gating and Grammatical Constraints for Neural Morphological Analysis of {Uzbek}},
  journal   = {AI},
  publisher = {MDPI},
  year      = {2026},
  note      = {Accepted for publication}
}
```

## Related packages

- [uzmorph-nn](https://pypi.org/project/uzmorph-nn/): word-level analysis (stem, suffix chain, features) with BiGRU, BiLSTM and Transformer taggers.
- [uzmorph-segtok](https://pypi.org/project/uzmorph-segtok/): morpheme segmentation and morphology-aware tokenizers.
- [UzMorphAnalyser](https://pypi.org/project/UzMorphAnalyser/): rule-based analyser built on the complete set of endings.

## Questions

Please open an issue at <https://github.com/UlugbekSalaev/uzmorph-net/issues>.

## Changelog

**0.2.0** (2026-12-02)

- The package now uses the network code of the paper (`model/`) and a checkpoint trained with the paper's script on the split of seed 17. Its test results are given above.
- Features have the names of the data (`Case`, `Number`, `Person`, ...); new `feats` string, `analyze_sentences()`, `to_conllu()` and the `uzmorph-net` command.
- The checkpoint is loaded with `torch.load(..., weights_only=True)` and strict parameter matching.
- The repository moved to <https://github.com/UlugbekSalaev/uzmorph-net> (the old address github.com/UlugbekSalaev/UzMorph-Transformers redirects here).

**0.1.0** (2026-11-27)

- First release. Its checkpoint had been trained on a different, random split of the whole corpus, so its scores were not comparable with the paper.
