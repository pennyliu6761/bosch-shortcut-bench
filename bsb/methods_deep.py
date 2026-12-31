"""CORAL + LR, MLP with domain normalisation, and DANN (Section 3.5.2, Table 10)."""
import copy
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from . import harness as H
from . import cfg
from .methods_linear import stats, src_machines, domain_norm_training, fit_logit

y, OP, M = H.y, H.OP, H.M
torch.set_num_threads(2)


def _lab(mask):
    return mask & np.isin(OP, cfg.label_ops(H.OPS))


def _shrink_cov(X, a=0.1):
    C = np.cov(X, rowvar=False); return (1 - a) * C + a * np.trace(C) / C.shape[0] * np.eye(C.shape[0])


def _isqrt(C):
    w, V = np.linalg.eigh(C); return V @ np.diag(1 / np.sqrt(np.maximum(w, 1e-6))) @ V.T


class CORALLR:
    """Machine-level CORAL-style whitening (each machine whitened with its own normal-window mean and shrunk covariance;
    the target uses its shot windows, k = 0 falls back to pooled source) + window logistic regression."""
    def __init__(s, C=1e-3, a=0.1): s.C = C; s.a = a; s.cache = {}

    def fit_fold(s, m, S, k):
        s.T = {}
        for mm in H.MACH:
            if mm == m or mm in H.EXCL:
                continue
            R = H.WX[H.rows(np.where((M == mm) & (y == 0))[0])]; s.T[mm] = (R.mean(0), _isqrt(_shrink_cov(R, s.a)))
        if k > 0:
            R = H.WX[H.rows(np.concatenate([S[(m, g)] for g in H.OPS]))]
        else:
            R = H.WX[H.rows(np.where(H.src_mask(m) & (y == 0))[0])]
        s.T[m] = (R.mean(0), _isqrt(_shrink_cov(R, s.a)))
        key = tuple(H.sources(m))          # the classifier does not depend on k or on the shots: fit it once per fold
        if key in s.cache:
            s.clf = s.cache[key]; return
        Z, L = [], []
        for mm in H.MACH:
            if mm == m or mm in H.EXCL:
                continue
            r = H.rows(np.where(_lab(M == mm))[0]); Z.append((H.WX[r] - s.T[mm][0]) @ s.T[mm][1]); L.append(cfg.train_y(y)[H.WF[r]])
        s.clf = fit_logit(s.C, np.vstack(Z), np.concatenate(L)); s.cache[key] = s.clf

    def prepare(s, m, g, src, shots, k): return dict(m=m, src=src, sm=src_machines(src))

    def score(s, r, c):
        mu, W = s.T[c['m']]; return s.clf.decision_function((H.WX[r] - mu) @ W)

    def ref(s, c):   # ordered by source machine, so it can be fused with the other scorers
        out = []
        for mm in c['sm']:
            mu, W = s.T[mm]
            out += [H.pool(s.clf.decision_function((H.WX[H.ROWS[i]] - mu) @ W)) for i in c['src'][M[c['src']] == mm]]
        return out


class CORALLR_EB(CORALLR):
    """Exploratory: CORAL whose target mean/covariance are shrunk toward pooled source with the EB weight (scalar t)."""
    def fit_fold(s, m, S, k):
        super().fit_fold(m, S, k)
        if k > 0:
            from .methods_linear import eb_ratio
            Rt = H.WX[H.rows(np.concatenate([S[(m, g)] for g in H.OPS]))]
            Rs = H.WX[H.rows(np.where((M != m) & (y == 0))[0])]
            t = float(np.median(eb_ratio(m))); w = k * t / (k * t + 1)
            s.T[m] = (w * Rt.mean(0) + (1 - w) * Rs.mean(0), _isqrt(w * _shrink_cov(Rt) + (1 - w) * _shrink_cov(Rs)))


class _GRL(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, l): ctx.l = l; return x.view_as(x)
    @staticmethod
    def backward(ctx, g): return -ctx.l * g, None


class _Net(nn.Module):
    def __init__(s, d_in, ndom=3):
        super().__init__()
        s.f = nn.Sequential(nn.Linear(d_in, 128), nn.ReLU(), nn.Dropout(0.2), nn.Linear(128, 64), nn.ReLU())
        s.c = nn.Linear(64, 1); s.d = nn.Sequential(nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, ndom))
    def forward(s, x, l=0.0):
        h = s.f(x); return s.c(h).squeeze(1), s.d(_GRL.apply(h, l))


class DeepWin:
    """mode='dann'  : global standardisation + domain-adversarial training (domains = 2 source machines + target shots)
       mode='mlp_dn': per-(machine, op) domain normalisation + MLP, no adversary.
       device: 'cpu' (default, reproduces the paper) or 'cuda'. GPU results can differ slightly.
       snap  : revision R1. Epochs whose weights are kept; score() then returns one column per kept epoch.
       log   : revision R1. Append one training curve per run to s.runs: training loss, and the accuracy of the
               discriminator after each epoch, separately for source and target windows and averaged over the domains.
       The seed is harness.INIT_SEED when that is set (revision R1: one initialisation per shot seed), else `seed`."""
    stochastic = True
    def __init__(s, mode='dann', epochs=6, lam=0.3, seed=0, device='cpu', snap=(), log=False):
        s.snap = tuple(snap); s.log = log; s.runs = []; s.mode = mode; s.ep = epochs; s.lam = lam; s.seed = seed
        s.dev = torch.device(device if (device == 'cpu' or torch.cuda.is_available()) else 'cpu')

    def fit_fold(s, m, S, k):
        seed = s.seed if H.INIT_SEED is None else H.INIT_SEED
        if s.mode == 'mlp_dn' and getattr(s, '_m', None) == (m, H.EXCL, seed):
            return
        s._m = (m, H.EXCL, seed); torch.manual_seed(seed); np.random.seed(seed)
        s.tZ = None
        if s.mode == 'mlp_dn':
            Z, L = domain_norm_training(m, True); Dm = np.zeros(len(L), int)
        else:
            allr = H.rows(np.where(H.src_mask(m))[0]); s.mu = H.WX[allr].mean(0); s.sd = H.WX[allr].std(0) + 1e-6
            srcm = H.sources(m); Z, L, Dm = [], [], []
            for j, mm in enumerate(srcm):
                r = H.rows(np.where(_lab(M == mm))[0])
                Z.append((H.WX[r] - s.mu) / s.sd); L.append(cfg.train_y(y)[H.WF[r]]); Dm.append(np.full(len(r), j))
            Z = np.vstack(Z); L = np.concatenate(L); Dm = np.concatenate(Dm)
            if k > 0:
                rt = H.rows(np.concatenate([S[(m, g)] for g in H.OPS]))
                s.tZ = torch.tensor((H.WX[rt] - s.mu) / s.sd, dtype=torch.float32, device=s.dev); s.tD = len(srcm)
        s.net = _Net(H.WX.shape[1]).to(s.dev)
        opt = torch.optim.Adam(s.net.parameters(), 1e-3, weight_decay=1e-4)
        X = torch.tensor(Z, dtype=torch.float32, device=s.dev); Y = torch.tensor(L, dtype=torch.float32, device=s.dev)
        Dd = torch.tensor(Dm, device=s.dev); pw = torch.tensor((1 - L.mean()) / max(L.mean(), 1e-6), device=s.dev)
        s.nets = []; s.hist = []
        for ep in range(s.ep):
            perm = torch.randperm(len(X)); cl = 0.0
            for b in range(0, len(X), 512):
                j = perm[b:b + 512].to(s.dev); lo, do = s.net(X[j], s.lam if s.mode == 'dann' else 0.0)
                loss = F.binary_cross_entropy_with_logits(lo, Y[j], pos_weight=pw)
                if s.mode == 'dann':
                    dl = F.cross_entropy(do, Dd[j])
                    if s.tZ is not None:
                        tj = torch.randint(0, len(s.tZ), (min(256, len(s.tZ)),)).to(s.dev); _, dt = s.net(s.tZ[tj], s.lam)
                        dl = dl + F.cross_entropy(dt, torch.full((len(tj),), s.tD, device=s.dev))
                    if s.log:
                        cl += loss.item() * len(j)
                    loss = loss + dl
                opt.zero_grad(); loss.backward(); opt.step()
            if s.log and s.mode == 'dann':      # no random numbers are drawn here, so the training is not changed
                s.net.eval()
                with torch.no_grad():
                    d = s.net(X)[1].argmax(1); acc = [(d[Dd == q] == q).float().mean().item() for q in torch.unique(Dd)]
                    tgt = (s.net(s.tZ)[1].argmax(1) == s.tD).float().mean().item() if s.tZ is not None else np.nan
                s.net.train(); every = acc + ([] if s.tZ is None else [tgt])
                s.hist.append(dict(epoch=ep + 1, class_loss=cl / len(X), domain_acc_source=float(np.mean(acc)), domain_acc_target=tgt,
                                   domain_acc_balanced=float(np.mean(every)), domain_chance=1 / len(every)))
            if ep + 1 in s.snap:
                s.nets.append(copy.deepcopy(s.net).eval())
        s.net.eval()
        if s.log:
            s.runs.append(s.hist)

    def _z(s, X, c):
        return (X - c['mu']) / c['sd'] if s.mode == 'mlp_dn' else (X - s.mu) / s.sd

    def prepare(s, m, g, src, shots, k):
        sm = src_machines(src)
        if s.mode == 'mlp_dn':
            if k > 0:
                mu, sd = stats(shots)
            else:
                st = [stats(src[M[src] == mm]) for mm in sm]; mu = np.mean([a for a, _ in st], 0); sd = np.mean([b for _, b in st], 0)
            return dict(mu=mu, sd=sd, src=src, sm=sm)
        return dict(src=src, sm=sm)

    def score(s, r, c):
        with torch.no_grad():
            if s.snap:
                X = torch.tensor(s._z(H.WX[r], c), dtype=torch.float32, device=s.dev)
                return np.stack([n(X)[0].cpu().numpy() for n in s.nets], 1)
            return s.net(torch.tensor(s._z(H.WX[r], c), dtype=torch.float32, device=s.dev))[0].cpu().numpy()

    def ref(s, c):
        out = []
        for mm in c['sm']:
            f = c['src'][M[c['src']] == mm]
            cc = dict(mu=stats(f)[0], sd=stats(f)[1]) if s.mode == 'mlp_dn' else c
            out += [H.pool(s.score(H.ROWS[i], cc)) for i in f]
        return out
