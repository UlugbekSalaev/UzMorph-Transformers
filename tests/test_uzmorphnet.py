"""Run with: python -m pytest tests"""
import pytest

from uzmorphnet import UzMorphNet, split_sentences, tokenize


@pytest.fixture(scope='module')
def analyzer():
    return UzMorphNet(device='cpu')


def test_example(analyzer):
    out = analyzer.analyze("Bolalar maktabga ketishdi.")
    assert [t['word'] for t in out] == ['Bolalar', 'maktabga', 'ketishdi', '.']
    assert [t['lemma'] for t in out] == ['bola', 'maktab', 'ket', '.']
    assert [t['pos'] for t in out] == ['NOUN', 'NOUN', 'VERB', 'PUNCT']
    assert out[1]['features'] == {'Case': 'Dat'} and out[1]['feats'] == 'Case=Dat'
    assert all(0.0 <= t['gate'] <= 1.0 for t in out)


def test_tokenized_input_and_batches_agree(analyzer):
    text = analyzer.analyze("Biz kecha uyga qaytdik.")
    tokens = analyzer.analyze(["Biz", "kecha", "uyga", "qaytdik", "."])
    assert text == tokens
    pair = analyzer.analyze_sentences([["Bolalar", "maktabga", "ketishdi", "."], ["Biz", "kecha", "uyga", "qaytdik", "."]])
    assert pair[1] == tokens


def test_tokenizer():
    assert tokenize("O‘zbekiston, ma'no va so-called!") == ['O‘zbekiston', ',', "ma'no", 'va', 'so-called', '!']
    assert split_sentences(['a', '.', 'b', '?', 'c']) == [['a', '.'], ['b', '?'], ['c']]


def test_conllu(analyzer):
    lines = analyzer.to_conllu("Bolalar maktabga ketishdi.").splitlines()
    assert lines[1] == '# text = Bolalar maktabga ketishdi.'
    rows = [l.split('\t') for l in lines if l and not l.startswith('#')]
    assert all(len(r) == 10 for r in rows) and rows[2][9] == 'SpaceAfter=No'


def test_empty(analyzer):
    assert analyzer.analyze("") == []
    assert analyzer.to_conllu("") == ''
