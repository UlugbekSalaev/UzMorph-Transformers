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

This is the model and the code of the paper *Adaptive Context–Morphology Gating and Grammatical Constraints for Neural Morphological Analysis of Uzbek* (O. Yusupov, U. Salaev, A. Babayarov, Sh. Kholikulov; AI, MDPI, 2026, accepted). The repository also holds the Gold and Silver data, the five experimental splits and the scripts that reproduce the paper (see [Reproducing the paper](#reproducing-the-paper)).

The trained model (27 MB) is included in the PyPI package, so nothing is downloaded at run time and a CPU is enough.

- PyPI: <https://pypi.org/project/uzmorph-net/>
- Source code and data: <https://github.com/UlugbekSalaev/uzmorph-net>

## Installation

```bash
pip install uzmorph-net
```

Requirements: Python 3.8 or newer and PyTorch 1.12 or newer. To train the models or run the checks of the paper, use this repository instead; see [Reproducing the paper](#reproducing-the-paper).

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
UzMorphNet(checkpoint_path="my_model.pt")     # a checkpoint made by verification/export_package_checkpoint.py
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

The bundled checkpoint is the full model of the paper trained on the split of seed 17 with the command

```bash
python run_ai_experiments.py --seeds 17 --variants full --regime curriculum --pretrain_epochs 5 --epochs 35
```

and copied into the package with `verification/export_package_checkpoint.py`. The network code of the package (`uzmorphnet/model`) is the code in `model/`.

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

`python verification/verify_package.py` recomputes these values with the package itself. It obtains the same values except Strict Bundle Exact Match 57.47 (one token of 971), because the package pads every word in the same way, whereas the training script pads to the longest word of each batch.

## Limitations

- About four in ten tokens have at least one wrong feature (Strict Bundle Exact Match is below 60%), and words that are not in the Gold training data are analysed much less accurately. Check the output before using it in an application.
- The lemmatizer generates lemmas freely and can produce non-words for unknown tokens. In the paper, a baseline that copies the lower-cased word reaches 63.99 ± 1.56% lemma exact match on the same test sets.
- The Gold data contain template sentences, and the Silver labels were produced automatically; see [Data](#data) and [Notes for interpreting the results](#notes-for-interpreting-the-results).
- Only the Uzbek Latin alphabet is supported.

## Reproducing the paper

### Contents at a glance

| Item | Location |
|---|---|
| Installable package (PyPI: uzmorph-net) | `uzmorphnet/` |
| Source corpus, before labeling | `Dataset/Uzbek_Morphology_Corpus.conllu` |
| Labeled corpus | `Dataset/Uzbek_Unified_Morphological_Dataset.conllu` |
| Gold partitions for seeds 17, 29, 43, 71, 97 | `Dataset/splits/seed_<seed>/gold_{train,dev,test}.conllu` |
| Silver pretraining data | `Dataset/splits/silver_train.conllu` |
| Silver labeling script | `data/unified_builder.py` |
| Splitting script | `data/scientific_data.py` |
| Model | `model/` |
| Training and evaluation | `run_ai_experiments.py`, `evaluate_ai_ready.py` |
| Statistics and gate analysis | `analysis/` |
| Checks of the data statements, of the invalid-combination metric and of the package | `verification/` |

### Setup

```bash
git clone https://github.com/UlugbekSalaev/uzmorph-net.git
cd uzmorph-net
pip install -r requirements.txt
```

### Check the data (about 5 minutes, no GPU)

```bash
python verification/verify_data.py
python verification/verify_icr.py
python verification/verify_package.py
```

Each line compares a recomputed value with the value stated in the paper and prints `OK` or `DIFF`. `verify_data.py` also regenerates all five splits and compares them with the files in `Dataset/splits`. `verify_package.py` evaluates the PyPI package on the test part of seed 17.

### Reproduce the experiments

```bash
# Curriculum training: full model and ablations
python run_ai_experiments.py --seeds 17 29 43 71 97 --variants full context morph concat no_consistency --regime curriculum --pretrain_epochs 5 --epochs 35

# Gold-only training, for the comparison with curriculum training
python run_ai_experiments.py --seeds 17 29 43 71 97 --variants full --regime gold --epochs 35

# Means, standard deviations and paired tests
python analysis/paired_tests.py
python analysis/paired_tests.py --metric invalid_combination_rate

# Gate analysis
python analysis/gate_analysis.py --regime curriculum
```

This is 30 training runs. A curriculum run takes roughly 1–2 hours on an 8-core CPU, and a GPU is used automatically when available. Each run writes `metrics.json`, `history.json` and a checkpoint to `results/ai_ready/<regime>/<variant>/seed_<seed>/`. Exact values can vary slightly with hardware and PyTorch version.

| Paper | Command | Output |
|---|---|---|
| Sections 4.1–4.3: data, Silver cascade, splits | `verification/verify_data.py` | console |
| Sections 5.1, 5.2, 5.4, 5.5, 5.6: metrics and ablations | `run_ai_experiments.py` | `metrics.json`, `summary_mean_std.csv` |
| Sections 5.3, 5.4, 5.5: paired statistics | `analysis/paired_tests.py` | console |
| Section 5.4: verification of the invalid-combination metric | `verification/verify_icr.py` | console |
| Section 5.7: gate analysis | `analysis/gate_analysis.py` | console |

### Data

| Subset | Instances | Unique sentences | Tokens | Use |
|---|---:|---:|---:|---|
| Gold | 2,859 | 1,098 | 8,986 | training, development, test |
| Silver | 14,978 | 14,863 | 112,693 | pretraining only |

No sentence occurs in both subsets, and Silver data are never used for model selection or evaluation.

**Gold.**

- Treebank-derived sentences: 680 sentences (7,534 tokens) derive from the UzUDT treebank. Of these, 542 match the current public release exactly, and 138 differ only in spelling or tokenization. The corpus uses its own lemma forms and feature names, so its labels are not identical to that release (agreement on the exact matches: 99.47% UPOS, 68.30% lemma).
- Template sentences: 418 short sentences (1,452 tokens) were generated from four UPOS patterns and a closed vocabulary of 47 lemmas to increase the coverage of inflected forms. They were not manually annotated or curated for semantic plausibility. They are listed in `verification/external/template_sentences.conllu` and make up 25–30 of the 110 sentences in each test set.

**Silver.** The Silver sentences (news text and short general-language sentences) were originally unannotated. `data/unified_builder.py` labels each token with this cascade:

1. Numeric tokens receive `NUM` with `NumType=Card` (0.76% of tokens).
2. A lowercase form found in a memory compiled from the annotated Gold instances copies its lemma, UPOS and features (38.00%).
3. Otherwise, the longest prefix found in the UzMorphAnalyser root lexicon gives the lemma and UPOS, with no features (58.50%).
4. Otherwise, the token is labeled `PROPN` if title-cased and `NOUN` if not, with its lowercase form as lemma (2.74%).

Silver labels were not manually corrected. On held-out Gold tokens across the five splits, the cascade reaches 77.95 ± 0.97% for UPOS, 63.02 ± 1.14% for lemmas and 58.98 ± 0.92% for complete feature strings.

**Splits.** The unique Gold sentences are divided into 878 training, 110 development and 110 test sentences by a rare-label-first stratified procedure. All variants of a seed use the same partition, so comparisons are paired. In all five splits, the partitions share no sentence and no development or test label is absent from Gold training data.

**Label format.** The files follow the CoNLL-U layout. In `Dataset/splits`, `CCONJ` and `SCONJ` appear as `CONJ`, and `Number[psor]` and `Person[psor]` appear as `Poss_Number` and `Poss_Person`.

### Notes for interpreting the results

- **Word-level overlap:** the memory in step 2 of the Silver cascade was compiled before partitioning, so Gold and Silver are separated at sentence level, not at word level. Across the splits, 1.77–2.18% of Silver tokens take their labels from word forms found only in held-out Gold partitions, and these forms cover 33.0–39.4% of Gold-training-OOV test tokens. Gold-training-OOV scores should be read with this in mind.
- **Feature coverage:** the paper's scheme has 14 attributes, but Degree, Question, Copula and Politeness have no positive support in the Gold data; the code builds output heads only for attributes with at least one value.
- **Invalid-combination metric:** the per-token predictions of the original runs were not stored. `verification/predictions` therefore holds predictions from a separate five-fold evaluation of the same architecture on the Uzbek-UT and Uzbek-TueCL treebanks, with a differently annotated Silver set.
- **Leipzig overlap:** the share of Silver sentences found in the Leipzig Corpora Collection (31.2%) is not recomputed here, because that file is not redistributed in this repository.

### Repository layout

```text
uzmorphnet/              the PyPI package: analyzer, network code (copy of model/), bundled checkpoint
Dataset/                 corpus, splits and auxiliary lexical resources
data/                    data loading, Silver labeling, splitting
model/                   encoders, gate, heads, losses, regularizer
analysis/                paired statistics and gate analysis
verification/            checks of the paper's data and metric statements, export and check of the package
run_ai_experiments.py    training and ablations
evaluate_ai_ready.py     evaluation metrics
config.py                model and path settings
```

To build the PyPI package: `pip install build` and `python -m build` (only `uzmorphnet/` goes into the package; see `MANIFEST.in`).

## Data sources and licenses

- **Code and model:** MIT License (`LICENSE`).
- **UD treebanks:** the UzUDT-derived Gold data and the Uzbek-UT, Uzbek-TueCL and UzUDT files in `verification/external` are redistributed under CC BY-SA 4.0, the license of the treebanks.
- **UzMorphAnalyser:** root and affix resources in `Dataset/UzMorphAnalyser`, from <https://github.com/UlugbekSalaev/UzMorphAnalyser>.
- **UniMorph:** the auxiliary lexicon in `Dataset/UniMorph` follows the terms of its source. It contributes to the character vocabulary only and creates no evaluation labels.
- **Silver text:** rights to the original texts remain with their sources. The sentences are provided so that the experiments can be reproduced.

## Citation

If you use uzmorph-net, the data or the splits, please cite the paper (the reference will be completed after publication):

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
