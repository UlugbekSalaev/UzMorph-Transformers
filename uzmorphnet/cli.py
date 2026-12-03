"""Command line: uzmorph-net "Bolalar maktabga ketishdi." [--conllu | --json]"""
import argparse
import json
import sys

from . import __version__
from .analyzer import UzMorphNet


def main(argv=None):
    ap = argparse.ArgumentParser(prog='uzmorph-net', description='Morphological analysis of Uzbek text.')
    ap.add_argument('text', nargs='*', help='text to analyse; if none is given, it is read from stdin')
    ap.add_argument('--conllu', action='store_true', help='print CoNLL-U')
    ap.add_argument('--json', action='store_true', help='print one JSON object per token')
    ap.add_argument('--version', action='version', version=f'uzmorph-net {__version__}')
    args = ap.parse_args(argv)

    text = ' '.join(args.text) if args.text else sys.stdin.read()
    analyzer = UzMorphNet()
    if args.conllu:
        sys.stdout.write(analyzer.to_conllu(text))
    elif args.json:
        for t in analyzer.analyze(text):
            print(json.dumps(t, ensure_ascii=False))
    else:
        analyzer.print_result(text)
    return 0


if __name__ == '__main__':
    sys.exit(main())
