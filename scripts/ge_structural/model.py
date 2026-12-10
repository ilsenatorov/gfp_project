"""Global epistasis with structural features, pooled over several proteins.

phi(variant) = sum over its mutation tokens of  w[token],   w = w_free + w_site[column] + g(token features)
y_hat        = a_p + b_p * sigmoid(s_p * phi + c_p)     one sigmoid head per training protein p

A token is (wild-type aa, alignment column, mutant aa), so effects are shared wherever two proteins make
the same substitution in the same column. `w_free` is L2-shrunk toward g(features), a small network on
the chemistry and structure of the substitution, which also scores tokens absent from training. A protein
with no training labels is predicted with the mean of the trained heads.

Floor and ceiling are bounded per protein; left free, L-BFGS can shrink the range to zero and park on a
constant prediction. Validation labels are used for early stopping and for choosing lambda only.
"""
import numpy as np, scipy.sparse as sp, scipy.sparse.linalg as sla, torch


def design(rel):
    """(sparse variant x token matrix, token list) from ':'-joined genotype strings ('wt' = none)."""
    toks = {}; r, c = [], []
    for i, g in enumerate(rel):
        for tk in ([] if g == 'wt' else g.split(':')):
            r.append(i); c.append(toks.setdefault(tk, len(toks)))
    T = sp.csr_matrix((np.ones(len(r)), (np.array(r), np.array(c))), shape=(len(rel), len(toks)))
    return T, list(toks)


def site_index(toks):
    """(site id per token, number of sites). A free per-site effect is what a per-landscape global
    epistasis fit gets from its 'site mutated' columns, and it lets a rare token borrow the average
    effect of mutating that site."""
    pos = sorted({int(t[1:-1]) for t in toks})
    at = {p: i for i, p in enumerate(pos)}
    return np.array([at[int(t[1:-1])] for t in toks]), len(pos)


def to_torch_sparse(T):
    T = T.tocoo()
    return torch.sparse_coo_tensor(np.vstack([T.row, T.col]), T.data.astype(np.float64),
                                   T.shape, dtype=torch.float64, check_invariants=False).coalesce()


def r2(y, p): return 1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum()


class GEStructural(torch.nn.Module):
    def __init__(self, F, n_genes, y0, prior=True, hidden=32, seed=0, site=None, n_site=0, linear=False):
        super().__init__()
        torch.manual_seed(seed); self.linear = linear   # linear: identity link instead of the sigmoid (ablation)
        self.F = torch.tensor(F); self.prior = prior; self.has_site = site is not None
        self.register_buffer('site', torch.tensor(site) if site is not None
                             else torch.zeros(F.shape[0], dtype=torch.long))
        self.w_site = torch.nn.Parameter(torch.zeros(max(n_site, 1), dtype=torch.float64))
        self.w_free = torch.nn.Parameter(torch.zeros(F.shape[0], dtype=torch.float64))
        self.g = torch.nn.Sequential(torch.nn.Linear(F.shape[1], hidden), torch.nn.Tanh(),
                                     torch.nn.Linear(hidden, 1)).double() if prior else None
        if prior:  # start the prior at zero so phi(init) comes from the ridge warm start alone
            torch.nn.init.zeros_(self.g[2].weight); torch.nn.init.zeros_(self.g[2].bias)
        lo, hi = y0
        self.register_buffer('a_lo', torch.tensor(lo - 0.5)); self.register_buffer('a_hi', torch.tensor(lo + 0.3))
        self.register_buffer('t_lo', torch.tensor(hi - 0.3)); self.register_buffer('t_hi', torch.tensor(hi + 0.3))
        self.pa = torch.nn.Parameter(torch.zeros(n_genes, dtype=torch.float64))   # -> floor, via sigmoid
        self.pt = torch.nn.Parameter(torch.zeros(n_genes, dtype=torch.float64))   # -> ceiling, via sigmoid
        self.s = torch.nn.Parameter(torch.ones(n_genes, dtype=torch.float64))     # slope
        self.c = torch.nn.Parameter(torch.zeros(n_genes, dtype=torch.float64))    # offset
        self.log_sd = torch.nn.Parameter(torch.full((n_genes,), np.log(0.3), dtype=torch.float64))

    def effects(self):
        """hierarchical token effect: free deviation + per-site effect + feature prior"""
        w = self.w_free
        if self.has_site: w = w + self.w_site[self.site]
        return w + self.g(self.F).squeeze(-1) if self.prior else w

    def phi(self, T):
        return torch.sparse.mm(T, self.effects().unsqueeze(-1)).squeeze(-1)

    def heads(self):
        a = self.a_lo + (self.a_hi - self.a_lo) * torch.sigmoid(self.pa)
        top = self.t_lo + (self.t_hi - self.t_lo) * torch.sigmoid(self.pt)
        return a, top - a

    def forward(self, T, gi):
        if self.linear: return self.s[gi] * self.phi(T) + self.c[gi]
        a, b = self.heads()
        z = self.s[gi] * self.phi(T) + self.c[gi]
        return a[gi] + b[gi] * torch.sigmoid(z)


def fit(T, y, gi, tr, va, n_genes, F, lam=1e-2, balance=1.0, tobit=False, cens=None, floors=None,
        prior=True, seed=0, steps=3000, rounds=40, patience=8, log=None, site=None, n_site=0,
        linear=False, free=True, **_):
    """Full-batch L-BFGS; Adam parks on a constant prediction for narrow-range landscapes.

    T       sparse variant x token design           y      labels, one per row of T
    gi      landscape index per row                 tr/va  boolean train / validation masks
    F       token features (n_tokens x n_features)  lam    L2 on w_free and w_site
    balance 1: equal weight per landscape, 0: weight by number of rows
    Early stopping on the mean of per-landscape validation R2. Returns (model, predictions for every
    row of T, info).
    """
    Tt = to_torch_sparse(T); yt = torch.tensor(y); git = torch.tensor(gi)
    itr = torch.tensor(np.where(tr)[0]); iva = torch.tensor(np.where(va)[0])
    y0 = (np.array([y[tr & (gi == k)].min() for k in range(n_genes)]),
          np.array([y[tr & (gi == k)].max() for k in range(n_genes)]))
    m = GEStructural(F, n_genes, y0, prior=prior, seed=seed, site=site, n_site=n_site, linear=linear)
    # Warm start: ridge effects rescaled to unit-sd phi, per-landscape offset at its median.
    w0 = sla.lsqr(T[tr], y[tr] - y[tr].mean(), damp=np.sqrt(max(lam, 1e-3)))[0]
    phi0 = T @ w0; sd0 = phi0[tr].std() or 1.0
    with torch.no_grad():
        if free: m.w_free.copy_(torch.tensor(w0 / sd0))
        m.c.copy_(torch.tensor(-np.array([np.median((phi0 / sd0)[tr & (gi == k)]) if (tr & (gi == k)).any() else 0.0
                                          for k in range(n_genes)])))
        if linear: m.c.copy_(torch.tensor([y[tr & (gi == k)].mean() for k in range(n_genes)]))
    if not free: m.w_free.requires_grad_(False)   # ablation: only the site term and the prior carry effects
    n_p = np.array([max((tr & (gi == k)).sum(), 1) for k in range(n_genes)], dtype=float)
    wt = torch.tensor((n_p.mean() / n_p) ** balance)
    cen = torch.tensor(np.zeros(len(y), bool) if cens is None else cens)
    flo = torch.tensor(np.zeros(n_genes) if floors is None else np.asarray(floors, dtype=float))
    Ttr, ytr, gtr, ctr = Tt.index_select(0, itr), yt[itr], git[itr], cen[itr]
    Tva, yva, gva = Tt.index_select(0, iva), yt[iva], git[iva]
    gi_va = gi[va]
    inner = max(1, steps // rounds)
    opt = torch.optim.LBFGS(m.parameters(), max_iter=inner, history_size=20, line_search_fn='strong_wolfe')

    def closure():
        opt.zero_grad()
        mu = m(Ttr, gtr)
        if tobit:
            sd = torch.exp(m.log_sd[gtr]); u = (flo[gtr] - mu) / sd
            per = torch.where(ctr, -torch.special.log_ndtr(u), 0.5 * ((ytr - mu) / sd) ** 2 + m.log_sd[gtr])
        else:
            per = (ytr - mu) ** 2
        # sum of squared errors + lam * sum(w^2), divided by n_train: a mean(w^2) penalty would be
        # about n_token times too weak
        loss = (per * wt[gtr]).mean() + lam * ((m.w_free ** 2).sum() + (m.w_site ** 2).sum()) / len(itr)
        loss.backward()
        return loss

    best = (-np.inf, None, 0)
    for rnd in range(rounds):
        loss = opt.step(closure)
        with torch.no_grad():
            p = m(Tva, gva).numpy()
        if not np.isfinite(p).all():
            break
        v = float(np.mean([r2(yva.numpy()[gi_va == k], p[gi_va == k]) for k in range(n_genes) if (gi_va == k).any()]))
        if v > best[0]:
            best = (v, {k: t.detach().clone() for k, t in m.state_dict().items()}, rnd)
        elif rnd - best[2] >= patience:
            break
        if log is not None:
            print(f'    round {rnd} loss {float(loss):.4f} val mean R2 {v:.4f}', flush=True, file=log)
    assert best[1] is not None, 'fit produced no finite validation prediction'
    m.load_state_dict(best[1])
    with torch.no_grad():
        pred = m(Tt, git).numpy()
    return m, pred, dict(val_mean_r2=best[0], best_round=best[2], lam=lam, balance=balance, tobit=tobit, prior=prior)


def tokenise(rows, mapping):
    """(':'-joined aligned tokens per row, {token: (gene, residue)}) from rows with `gene` and `genotype`;
    mapping[gene][residue] is the alignment column."""
    owner, aligned = {}, []
    for row in rows:
        out = []
        for t in ([] if row['genotype'] == 'wt' else row['genotype'].split(':')):
            residue = int(t[1:-1]); token = f'{t[0]}{mapping[row["gene"]][residue]}{t[-1]}'
            out.append(token); owner.setdefault(token, (row['gene'], residue))
        aligned.append(':'.join(out) or 'wt')
    return aligned, owner


def predict(m, T):
    """mean over the trained heads (the target protein has none of its own)"""
    with torch.no_grad():
        phi = m.phi(to_torch_sparse(T)); a, b = m.heads()
        p = (a[:, None] + b[:, None] * torch.sigmoid(m.s[:, None] * phi[None, :] + m.c[:, None])).mean(0).numpy()
    assert np.isfinite(p).all(), 'non-finite prediction'
    assert p.std() > 1e-6, 'constant prediction: the target tokens are all out of vocabulary'
    return p
