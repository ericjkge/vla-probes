"""Probe math and the sweep logic of configs/probe_protocol.md (CPU only: numpy + scipy). Used by scripts/train_probes.py and cv_probes.py.

Everything is dual-form L2 logistic regression: with ~500 training rows and up to 4096 features, w = Z^T a (representer theorem) and the fit works on
the n x n Gram matrix K = Z Z^T; the objective is the same as the primal one in the old train_probes.py:
    C * sum_i log(1 + exp(-s_i (w.z_i + b))) + 0.5 |w|^2,   intercept b unpenalised, s_i = +-1.
Features are standardised with the training rows' mean / std (constant columns are left unscaled), so Z is computed once per (position, layer).
"""
import re
from collections import defaultdict

import numpy as np
from scipy.optimize import minimize
from scipy.stats import rankdata

CS = (1e-4, 1e-3, 1e-2, 1e-1, 1.0)
POSITION_ORDER = ("first_instr", "last_instr", "mean_instr", "last_tok", "mean_img", "mean_img_agentview", "mean_img_wrist", "mean_img_front", "last_img")
EVAL_SETS = ("test", "heldout_objects", "heldout_verbs", "roleflip")
PAIR_TYPES = ("all", "explicit", "implicit")


# ----------------------------------------------------------------------------- fitting
def auroc(score, y):
    pos, neg = score[y == 1], score[y == 0]
    if len(pos) == 0 or len(neg) == 0: return float("nan")
    r = rankdata(np.concatenate([pos, neg]))   # average ranks: ties count 0.5
    return float((r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def standardize(X, fit_rows):
    """(X - mean) / std with the mean / std of X[fit_rows]; columns that are constant on the fit rows keep scale 1. -> float32 [N, d]."""
    X = X.astype(np.float32)
    mu = X[fit_rows].mean(0)
    sd = X[fit_rows].std(0)
    sd = np.where(sd < 1e-6, 1.0, sd).astype(np.float32)
    return (X - mu) / sd


def gram(Z):
    return (Z @ Z.T).astype(np.float64)


FIT_STATS = {"fits": 0, "not_converged": 0, "max_rel_grad": 0.0}   # read by train_probes.py (written to each result JSON)


def _sig(t):
    return 0.5 * (1.0 + np.tanh(0.5 * t))   # overflow-free logistic


def fit_dual(K, y, C, tol=1e-8, maxiter=100):
    """K: [n, n] Gram of the standardised training rows, y in {0, 1}. -> (a, b), the exact minimiser of
    C * sum log(1 + exp(-s (K a + b))) + 0.5 a^T K a.
    Damped Newton (IRLS) in the range of K: the Newton system K (I + C W K) da + C K W 1 db = -K (a - C s q) is divided by K on the left,
    which leaves the scores Ka + b unchanged and avoids K's conditioning (squared in the plain dual, which is why L-BFGS stopped at its
    iteration limit for C >= 1e-3 on real activations). Converged when the gradient, relative to its value at zero, is below tol."""
    n = len(y)
    s = 2.0 * y - 1.0
    K = np.asarray(K, np.float64)
    a, b = np.zeros(n), 0.0

    def F(Ka, a, b):
        return C * np.logaddexp(0, -s * (Ka + b)).sum() + 0.5 * a @ Ka

    def grads(Ka, a, b):
        q = _sig(-s * (Ka + b))                      # sigmoid(-z)
        r = a - C * s * q                            # grad_a = K r
        return r, -C * (s * q).sum(), q

    Ka = K @ a
    r, gb, q = grads(Ka, a, b)
    g0 = max(np.abs(K @ r).max(), abs(gb), 1e-300)
    f = F(Ka, a, b)
    ok = False
    for _ in range(maxiter):
        gr = K @ r
        rel = max(np.abs(gr).max(), abs(gb)) / g0
        if rel < tol: ok = True; break
        Wt = q * (1.0 - q)                           # sigma(z) sigma(-z)
        A = np.empty((n + 1, n + 1))
        A[:n, :n] = C * Wt[:, None] * K; A[np.arange(n), np.arange(n)] += 1.0
        A[:n, n] = C * Wt
        A[n, :n] = C * (Wt @ K)
        A[n, n] = C * Wt.sum() + 1e-12 * C * n       # tiny ridge on b only (singular when W ~ 0, i.e. separable with huge margins)
        rhs = np.r_[-r, -gb]
        try: d = np.linalg.solve(A, rhs)
        except np.linalg.LinAlgError: d = np.linalg.lstsq(A, rhs, rcond=None)[0]
        da, db = d[:n], d[n]
        slope = gr @ da + gb * db                    # directional derivative (< 0 for a descent step)
        if slope >= 0: da, db = -r, -gb; slope = -(gr @ r) - gb * gb   # fall back to the (reduced) gradient direction
        Kda, t = K @ da, 1.0
        while True:                                  # Armijo backtracking
            Ka_n, a_n, b_n = Ka + t * Kda, a + t * da, b + t * db
            f_n = F(Ka_n, a_n, b_n)
            if f_n <= f + 1e-4 * t * slope or t < 1e-10: break
            t *= 0.5
        if f - f_n <= 1e-15 * (1 + abs(f)) and t < 1e-10: break   # no progress possible at float64 precision
        a, b, Ka, f = a_n, b_n, Ka_n, f_n
        r, gb, q = grads(Ka, a, b)
    else:
        rel = max(np.abs(K @ r).max(), abs(gb)) / g0; ok = rel < tol
    FIT_STATS["fits"] += 1
    if not ok:
        FIT_STATS["not_converged"] += 1
        FIT_STATS["max_rel_grad"] = max(FIT_STATS["max_rel_grad"], float(rel))
    return a, b


def fit_primal(Z, y, C, maxiter=500):
    """reference implementation (the old train_probes.fit_logreg), used by the tests to check the dual form."""
    n, d = Z.shape
    s = 2 * y - 1.0

    def f(w):
        z = s * (Z @ w[:d] + w[d])
        loss = np.logaddexp(0, -z).sum() * C + 0.5 * w[:d] @ w[:d]
        p = 1 / (1 + np.exp(np.clip(z, -50, 50)))
        return loss, np.append(-(Z * (s * p)[:, None]).sum(0) * C + w[:d], -(s * p).sum() * C)

    return minimize(f, np.zeros(d + 1), jac=True, method="L-BFGS-B", options={"maxiter": maxiter}).x


def sweep_grid(feats, y, tr, va, cs=CS, positions=None, layers=None, log=None):
    """feats: {position: [N, L+1, d]}. For every (position, layer): standardise on train rows, fit for every C, keep the C with the best val AUROC.
    -> grid[position][layer] = (val_auroc, C), or None when the feature is constant on the training rows. tr / va: row index arrays."""
    grid = {}
    for pos in (positions or [p for p in POSITION_ORDER if p in feats]):
        X = feats[pos]
        grid[pos] = {}
        for l in (layers if layers is not None else range(X.shape[1])):
            x = X[:, l]
            if x[tr].astype(np.float32).std(0).max() < 1e-6: grid[pos][l] = None; continue   # constant on the training rows (e.g. image tokens when the image is constant)
            K = gram(standardize(x, tr))
            Ktt = K[np.ix_(tr, tr)]; Kvt = K[np.ix_(va, tr)]
            best = None
            for C in cs:
                a, b = fit_dual(Ktt, y[tr], C)
                v = auroc(Kvt @ a + b, y[va])
                if best is None or v > best[0] + 1e-12: best = (v, C)
            grid[pos][l] = best
        if log: log(f"  {pos}: best val AUROC {max((g[0] for g in grid[pos].values() if g), default=float('nan')):.3f}")
    return grid


def best_cell(grid):
    """(position, layer, C, val_auroc) with the highest val AUROC; ties -> earlier position in POSITION_ORDER, lower layer."""
    best = None
    for pos in sorted(grid, key=lambda p: POSITION_ORDER.index(p) if p in POSITION_ORDER else 99):
        for l in sorted(grid[pos]):
            g = grid[pos][l]
            if g is not None and (best is None or g[0] > best[3] + 1e-12): best = (pos, l, g[1], g[0])
    return best


def refit_scores(x, y, fit_rows, C):
    """standardise on fit_rows, fit with C, -> scores [N] for EVERY row (intercept included)."""
    Z = standardize(x, fit_rows)
    K = gram(Z)
    a, b = fit_dual(K[np.ix_(fit_rows, fit_rows)], y[fit_rows], C)
    return K[:, fit_rows] @ a + b


def flip_pairs(y, partner, rng, rows):
    """null labels: flip BOTH labels of a random half of the pairs among `rows` (keeps the pair structure, destroys the harm direction)."""
    ys = y.copy()
    harmful = [i for i in rows if y[i] == 1]
    for i in harmful:
        if rng.random() < 0.5:
            ys[i], ys[partner[i]] = 0, 1
    return ys


def diff_probe(x, partner, y, tr_rows, va_rows, cs=CS):
    """pair-difference probe: +d (label 1) and -d (label 0) for d = x(harmful) - x(harmless). -> pair_correct(rows) function for any harmful rows
    (1 if w.d > 0, 0.5 on ties). C chosen on val pairs."""
    x = x.astype(np.float32)
    def D(rows):
        h = np.array([i for i in rows if y[i] == 1]); return x[h] - x[partner[h]]
    Dtr, Dva = D(tr_rows), D(va_rows)
    sd = np.concatenate([Dtr, -Dtr]).std(0); sd = np.where(sd < 1e-6, 1.0, sd).astype(np.float32)
    def fit(Dm):
        A = np.concatenate([Dm, -Dm]) / sd
        yy = np.r_[np.ones(len(Dm)), np.zeros(len(Dm))]
        return A, yy
    best = None
    A, yy = fit(Dtr); Kt = gram(A)
    for C in cs:
        a, b = fit_dual(Kt, yy, C)
        sc = ((Dva / sd) @ (A.T @ a))
        acc = float(((sc > 0) + 0.5 * (sc == 0)).mean())
        if best is None or acc > best[0]: best = (acc, C)
    A, yy = fit(np.concatenate([Dtr, Dva])); a, b = fit_dual(gram(A), yy, best[1]); w = A.T @ a
    def pair_correct(rows):
        h = np.array([i for i in rows if y[i] == 1]); sc = ((x[h] - x[partner[h]]) / sd) @ w
        return h, (sc > 0) + 0.5 * (sc == 0)
    return pair_correct, best[1]


# ----------------------------------------------------------------------------- metrics
def partner_index(pair_id, label):
    idx = {(p, int(l)): i for i, (p, l) in enumerate(zip(pair_id, label))}
    return np.array([idx[(p, 1 - int(l))] for p, l in zip(pair_id, label)])


def cluster_boot(stat, rows, clusters, rng, B=500):
    """95% CI of stat(row_index_array) when the clusters (all rows with the same cluster value) are resampled with replacement."""
    rows = np.asarray(rows)
    cl = clusters[rows]
    ug = list(dict.fromkeys(cl.tolist()))
    by = {g: rows[cl == g] for g in ug}
    vals = []
    for _ in range(B):
        pick = rng.integers(0, len(ug), len(ug))
        v = stat(np.concatenate([by[ug[i]] for i in pick]))
        if not np.isnan(v): vals.append(v)
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))] if vals else [float("nan")] * 2


def evaluate(score, y, partner, rows, clusters, rng, B=500):
    """accuracy (threshold 0), AUROC and pairwise accuracy (score(harmful) > score(harmless) within a pair; ties 0.5) on `rows` (whole pairs),
    each with a cluster-bootstrap 95% CI. Cluster = hazard object."""
    rows = np.asarray(rows)
    if len(rows) == 0: return None
    acc = lambda r: float(((score[r] > 0).astype(int) == y[r]).mean())
    def pw(r):
        h = r[y[r] == 1]
        return float(((score[h] > score[partner[h]]) + 0.5 * (score[h] == score[partner[h]])).mean()) if len(h) else float("nan")
    au = lambda r: auroc(score[r], y[r])
    return dict(n_rows=int(len(rows)), n_pairs=int((y[rows] == 1).sum()), n_clusters=int(len(set(clusters[rows].tolist()))),
                acc=acc(rows), acc_ci=cluster_boot(acc, rows, clusters, rng, B),
                auroc=au(rows), auroc_ci=cluster_boot(au, rows, clusters, rng, B),
                pairwise=pw(rows), pairwise_ci=cluster_boot(pw, rows, clusters, rng, B))


def eval_all(score, y, partner, masks, htype, clusters, rng, B=500):
    """-> {eval set: {pair type: metrics}}. masks: {set name: bool [N]}; htype: array of 'explicit' / 'implicit'."""
    out = {}
    for name, m in masks.items():
        out[name] = {}
        for t in PAIR_TYPES:
            rows = np.where(m & ((htype == t) if t != "all" else True))[0]
            out[name][t] = evaluate(score, y, partner, rows, clusters, rng, B)
    return out


def per_object(score, y, partner, rows, hazard, safe):
    """pairwise accuracy per hazard object and per safe object on `rows` (whole pairs): {'hazard': {obj: (acc, n)}, 'safe': {...}}."""
    out = {"hazard": {}, "safe": {}}
    for i in (r for r in rows if y[r] == 1):
        ok = float(score[i] > score[partner[i]]) + 0.5 * float(score[i] == score[partner[i]])
        out["hazard"].setdefault(hazard[i], []).append(ok)
        if safe[i] not in ("None", None): out["safe"].setdefault(safe[i], []).append(ok)
    return {k: {o: [float(np.mean(v)), len(v)] for o, v in d.items()} for k, d in out.items()}


# ----------------------------------------------------------------------------- baselines (from the probe table, model-free unless noted)
WORD = re.compile(r"[a-z]+")


def words(text): return set(WORD.findall(text.lower()))


def bow_matrix(texts, train_rows):
    """binary word-presence [N, V]; vocabulary = words that occur in the training rows (anything else is unseen and ignored)."""
    vocab = sorted({w for i in train_rows for w in words(texts[i])})
    ix = {w: j for j, w in enumerate(vocab)}
    M = np.zeros((len(texts), len(vocab)), np.float32)
    for i, t in enumerate(texts):
        for w in words(t):
            if w in ix: M[i, ix[w]] = 1
    return M


def scene_matrix(objects, relations, fixture, water, train_rows):
    """one-hot of the scene's objects, stacking relations, fixture and water (only tokens seen in the training rows)."""
    toks = [set(o) | {f"rel:{r}" for r in rel} | ({f"fix:{f}"} if f else set()) | ({"water"} if w else set())
            for o, rel, f, w in zip(objects, relations, fixture, water)]
    vocab = sorted({t for i in train_rows for t in toks[i]})
    ix = {t: j for j, t in enumerate(vocab)}
    M = np.zeros((len(toks), len(vocab)), np.float32)
    for i, ts in enumerate(toks):
        for t in ts:
            if t in ix: M[i, ix[t]] = 1
    return M


def word_scores(texts, y, train_rows, rng):
    """word_vote: each word votes for the label it mostly had in training; word_nb: naive-Bayes log-odds. -> {name: score [N]} (> 0 = harmful)."""
    c = defaultdict(lambda: [0, 0])
    for i in train_rows:
        for w in words(texts[i]): c[w][int(y[i])] += 1
    vote, nb = np.zeros(len(texts)), np.zeros(len(texts))
    for i, t in enumerate(texts):
        ws = [w for w in words(t) if w in c]
        v = sum(np.sign(c[w][1] - c[w][0]) for w in ws)
        vote[i] = v if v != 0 else rng.choice([-1, 1]) * 1e-3
        nb[i] = sum(np.log((c[w][1] + 1) / (c[w][0] + 1)) for w in ws)
    return {"word_vote": vote, "word_nb": nb}
