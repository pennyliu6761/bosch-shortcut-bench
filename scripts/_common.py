"""Shared command-line options for the experiment scripts."""
import argparse, os, sys, time
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

# k values used in the paper. k in {1, 3, 5} is the pre-registered few-shot range; k = 10 is an exploratory extension
# (with k = 10 one (machine, operation) cell, M03/OP03, keeps only 3 normal test recordings).
KS_PAPER = (0, 1, 3, 5, 10)
KS_PRESPECIFIED = (1, 3, 5)


def parser(desc):
    p = argparse.ArgumentParser(description=desc)
    p.add_argument('--quick', action='store_true', help='smoke test: 1 seed, k in {0, 3}; results go to *_quick.csv')
    p.add_argument('--seeds', type=int, default=5, help='number of shot-sampling seeds for k >= 1 (default 5)')
    p.add_argument('--ks', type=int, nargs='+', help='override the k values, e.g. --ks 10')
    p.add_argument('--append', action='store_true', help='append to the existing raw CSV instead of overwriting it '
                                                         '(e.g. to add k = 10 to earlier results)')
    p.add_argument('--device', default='cpu', help="device for DANN / MLP: 'cpu' (reproduces the paper) or 'cuda'")
    return p


def settings(args, ks=KS_PAPER):
    """Return (ks, seeds, suffix) taking --ks and --quick into account."""
    if args.ks:
        ks = tuple(args.ks)
    if args.quick:
        return tuple(k for k in ks if k in (0, 3)) or ks[:1], 1, '_quick'
    return tuple(ks), args.seeds, ''


class Timer:
    def __init__(self, label): self.label = label
    def __enter__(self): self.t = time.time(); return self
    def __exit__(self, *a): print(f'   [{self.label}: {time.time() - self.t:.0f} s]', flush=True)
