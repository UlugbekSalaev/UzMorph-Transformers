"""Sentence-level morphological analysis of Uzbek with the model of the paper
"Adaptive Context-Morphology Gating and Grammatical Constraints for Neural Morphological Analysis of Uzbek".

The network code in uzmorphnet/model is the code of the paper (model/ in the repository).
"""
import os
import re
from types import SimpleNamespace
from typing import Dict, List, Optional, Sequence, Union

import torch

from .model.model import UzbekMorphModel

PACKAGE_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_CHECKPOINT = os.path.join(PACKAGE_DIR, 'checkpoints', 'uzmorph_net_full_seed17.pt')

# model task -> feature name in the data (CoNLL-U FEATS)
TASK_FEATURE = {
    'case': 'Case', 'number': 'Number', 'person': 'Person', 'possession': 'Possession',
    'tense': 'Tense', 'mood': 'Mood', 'verb_voice': 'Voice', 'verb_form': 'VerbForm',
    'degree': 'Degree', 'negative': 'Polarity', 'question': 'Question', 'copula': 'Copula',
    'polite': 'Polite',
}
MAX_WORD_LEN = 50    # characters per word, as in training
MAX_SENT_LEN = 128   # tokens per sentence, as in training
_CNN_MARGIN = 4      # zero positions after every word, so a word's encoding does not depend on the batch
_SPECIAL = {'<PAD>', '<UNK>', '<BOS>', '<EOS>'}
_TOKEN_RE = re.compile(r"\w+(?:['`‘’ʻʼ-]\w+)*|[^\w\s]")
_SENT_END = {'.', '!', '?', '…'}


def tokenize(text: str) -> List[str]:
    """Split raw text into word and punctuation tokens (o‘zbek, ma'no and so-called stay one token)."""
    return _TOKEN_RE.findall(text)


def _token_spans(text: str):
    return [(m.group(), m.start(), m.end()) for m in _TOKEN_RE.finditer(text)]


def split_sentences(tokens: Sequence) -> List[list]:
    """Cut a token list after . ! ? and … and into pieces of at most 128 tokens.
    The items may be strings or (token, start, end) tuples."""
    sents, cur = [], []
    for tok in tokens:
        cur.append(tok)
        if (tok if isinstance(tok, str) else tok[0]) in _SENT_END or len(cur) == MAX_SENT_LEN:
            sents.append(cur)
            cur = []
    if cur:
        sents.append(cur)
    return sents


def _load(path, device):
    try:
        return torch.load(path, map_location=device, weights_only=True)
    except TypeError:  # PyTorch < 1.13 has no weights_only argument
        return torch.load(path, map_location=device)


class UzMorphNet:
    """Joint POS, morphological feature and lemma prediction for Uzbek sentences.

    Args:
        checkpoint_path: a checkpoint made for this package; by default the bundled model.
        device: 'cpu', 'cuda' or a torch.device; CUDA is used when available.
    """

    def __init__(self, checkpoint_path: Optional[str] = None, device: Optional[str] = None):
        if device is None:
            device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.device = torch.device(device)
        self.checkpoint_path = checkpoint_path or DEFAULT_CHECKPOINT
        ckpt = _load(self.checkpoint_path, self.device)
        self.info = ckpt.get('info', {})
        self.label_vocabs = ckpt['label_vocabs']
        cfg = SimpleNamespace(**ckpt['config'])
        self.model = UzbekMorphModel(cfg, self.label_vocabs, compat_matrix=None, encoder_type='transformer',
                                     use_gating=True, use_consistency=False, use_uncertainty=True,
                                     fusion_mode='gated').to(self.device)
        self.model.load_state_dict(ckpt['model_state_dict'])
        self.model.eval()

        self.char_vocab = self.label_vocabs['char']
        self.token_vocab = self.label_vocabs['token']
        self.inv = {task: {i: v for v, i in voc.items()} for task, voc in self.label_vocabs.items()}
        self.tasks = list(self.model.classification_heads.task_names)

    # -- encoding -------------------------------------------------------------------------------
    def _encode(self, sentences):
        S = max(len(s) for s in sentences)
        W = max(len(t[:MAX_WORD_LEN]) for s in sentences for t in s) + _CNN_MARGIN
        unk_c, unk_t = self.char_vocab.get('<UNK>', 1), self.token_vocab.get('<UNK>', 1)
        chars = torch.zeros(len(sentences), S, W, dtype=torch.long)
        toks = torch.zeros(len(sentences), S, dtype=torch.long)
        for b, sent in enumerate(sentences):
            for j, tok in enumerate(sent):
                ids = [self.char_vocab.get(c, unk_c) for c in tok[:MAX_WORD_LEN]]
                chars[b, j, :len(ids)] = torch.tensor(ids, dtype=torch.long)
                toks[b, j] = self.token_vocab.get(tok.lower(), unk_t)
        lengths = torch.tensor([len(s) for s in sentences], dtype=torch.long)
        return chars.to(self.device), toks.to(self.device), lengths.to(self.device)

    def _lemma(self, ids):
        out = []
        for i in ids:
            ch = self.inv['char'].get(int(i), '')
            if ch in ('<PAD>', '<EOS>'):
                break
            if ch not in _SPECIAL:
                out.append(ch)
        return ''.join(out)

    @torch.no_grad()
    def predict_labels(self, sentences: Sequence[Sequence[str]], batch_size: int = 32) -> List[List[Dict]]:
        """Raw predictions for tokenized sentences: every task label (including '<NONE>'), lemma and gate."""
        sentences = [list(s)[:MAX_SENT_LEN] for s in sentences]
        result = [[] for _ in sentences]
        order = [i for i, s in enumerate(sentences) if s]
        for start in range(0, len(order), batch_size):
            idx = order[start:start + batch_size]
            batch = [sentences[i] for i in idx]
            chars, toks, lengths = self._encode(batch)
            out = self.model(chars, token_ids=toks, lengths=lengths, target_lemma_chars=None)
            labels = {t: out['logits'][t].argmax(-1).tolist() for t in self.tasks}
            lemmas = out['lemma_logits'].argmax(-1).tolist()
            gates = out['gate'].mean(-1).tolist() if out.get('gate') is not None else None
            for b, i in enumerate(idx):
                for j, tok in enumerate(batch[b]):
                    rec = {'word': tok, 'lemma': self._lemma(lemmas[b][j])}
                    rec.update({t: self.inv[t].get(labels[t][b][j], '<NONE>') for t in self.tasks})
                    rec['gate'] = round(float(gates[b][j]), 4) if gates is not None else None
                    result[i].append(rec)
        return result

    # -- public API -----------------------------------------------------------------------------
    @staticmethod
    def _readable(rec):
        feats = {TASK_FEATURE[t]: v for t, v in rec.items()
                 if t in TASK_FEATURE and v not in ('<NONE>', '<PAD>')}
        pos = rec.get('pos')
        return {
            'word': rec['word'],
            'lemma': rec['lemma'],
            'pos': pos if pos not in (None, '<NONE>', '<PAD>') else '_',
            'features': feats,
            'feats': '|'.join(f'{k}={feats[k]}' for k in sorted(feats, key=str.lower)) or '_',
            'gate': rec['gate'],
        }

    def analyze_sentences(self, sentences: Sequence[Sequence[str]], batch_size: int = 32) -> List[List[Dict]]:
        """Analyse tokenized sentences; returns one list of token dictionaries per sentence."""
        return [[self._readable(r) for r in sent] for sent in self.predict_labels(sentences, batch_size)]

    def analyze(self, text: Union[str, Sequence[str]], batch_size: int = 32) -> List[Dict]:
        """Analyse a text (str) or one tokenized sentence (list of tokens).

        Returns a list with one dictionary per token:
        {'word', 'lemma', 'pos', 'features' (dict), 'feats' (CoNLL-U string), 'gate'}.
        """
        sentences = split_sentences(tokenize(text)) if isinstance(text, str) else [list(text)]
        return [tok for sent in self.analyze_sentences(sentences, batch_size) for tok in sent]

    def to_conllu(self, text: str) -> str:
        """Analyse a text and return it in CoNLL-U format.

        ID, FORM, LEMMA, UPOS and FEATS are filled; MISC holds SpaceAfter=No where the next token follows without
        a space. HEAD, DEPREL and DEPS are left empty (the model does not parse).
        """
        span_sents = split_sentences(_token_spans(text))
        analysed = self.analyze_sentences([[t for t, _, _ in s] for s in span_sents])
        lines = []
        for k, (spans, sent) in enumerate(zip(span_sents, analysed), 1):
            lines.append(f'# sent_id = {k}')
            lines.append('# text = ' + text[spans[0][1]:spans[-1][2]])
            for j, (t, (_, start, end)) in enumerate(zip(sent, spans), 1):
                glued = j < len(spans) and spans[j][1] == end
                misc = 'SpaceAfter=No' if glued else '_'
                lines.append(f"{j}\t{t['word']}\t{t['lemma'] or '_'}\t{t['pos']}\t_\t{t['feats']}\t_\t_\t_\t{misc}")
            lines.append('')
        return '\n'.join(lines) + ('\n' if lines else '')

    def print_result(self, text: Union[str, Sequence[str]]) -> List[Dict]:
        """Analyse a text and print one line per token: word, lemma, POS and features."""
        results = self.analyze(text)
        for t in results:
            print(f"{t['word']:18s} {t['lemma']:16s} {t['pos']:6s} {t['feats']}")
        return results

    def __repr__(self):
        return f"UzMorphNet(checkpoint='{os.path.basename(self.checkpoint_path)}', device='{self.device}')"
