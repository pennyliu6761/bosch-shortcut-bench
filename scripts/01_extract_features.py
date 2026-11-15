"""Step 1: window features. 'main' is used everywhere; 'alt' only for Confirmation 2."""
import _common
import argparse
from bsb import features

if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--sets', nargs='+', default=['main', 'alt'])
    for name in p.parse_args().sets:
        print(name, features.extract(name), flush=True)
