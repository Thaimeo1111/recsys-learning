"""Ngày 14: lọc cộng tác user-user [L2 tr.14 đến 19], tự viết bằng numpy.

Pearson [L2 tr.14]: sim(a, b) = Σ_{p∈P} (r_ap − r̄_a)(r_bp − r̄_b) / (sqrt(Σ_P (r_ap − r̄_a)²)·sqrt(Σ_P (r_bp − r̄_b)²)),
    P = phim cả a và b đã chấm. Trung bình r̄ trong công thức sim tính trên P (hệ số tương quan Pearson của
    hai dãy điểm trên P); cách này cho đúng các số trong ví dụ Alice [L2 tr.15] (0.85, 0.71, 0.00, −0.79).
Dự đoán [L2 tr.17]: pred(a, p) = r̄_a + Σ_{b∈N} sim(a, b)·(r_bp − r̄_b) / Σ_{b∈N} sim(a, b),
    r̄ = trung bình mọi rating của user; N = k user giống a nhất trong số user đã chấm p, chỉ lấy sim > 0
    (chọn láng giềng theo số cố định [L2 tr.19]).
Cải tiến [L2 tr.19] "trọng số giảm khi 2 user có ít phim chung": significance weighting
    sim' = sim·min(|P|, 50)/50 (Herlocker et al. 1999; con số 50 là ngoài slides).
Biến thể "tổng" (ngoài slides, giống E13): điểm = Σ_{b∈N} sim(a, b)·r_bp, không chia mẫu.
"""
import numpy as np


class UserData:
    """Ma trận rating dày của nhóm user "láng giềng" (users x items)."""

    def __init__(self, ratings):
        self.users = np.sort(ratings.userId.unique())
        self.movie_ids = np.sort(ratings.movieId.unique())
        self.index = {m: i for i, m in enumerate(self.movie_ids)}
        ui = np.searchsorted(self.users, ratings.userId.to_numpy())
        ii = np.searchsorted(self.movie_ids, ratings.movieId.to_numpy())
        self.R = np.zeros((len(self.users), len(self.movie_ids)), dtype=np.float32)
        self.B = np.zeros_like(self.R)
        self.R[ui, ii] = ratings.rating.to_numpy()
        self.B[ui, ii] = 1.0
        self.R2 = self.R * self.R
        self.mean = self.R.sum(1) / self.B.sum(1)
        self.Dev = (self.R - self.mean[:, None]) * self.B       # r_bp − r̄_b, 0 nếu b chưa chấm p

    def target_vectors(self, movie_ids, ratings):
        """Vector rating của user đích trên cột của ma trận (bỏ phim không có trong ma trận)."""
        r = np.zeros(len(self.movie_ids), dtype=np.float32)
        b = np.zeros_like(r)
        for m, x in zip(movie_ids, ratings):
            j = self.index.get(m)
            if j is not None:
                r[j], b[j] = x, 1.0
        return r, b

    def pearson(self, r, b):
        """Pearson giữa user đích (r, b) và mọi user trong ma trận, trung bình tính trên P. Trả (sim, |P|)."""
        n = self.B @ b
        sa, sb = self.B @ r, self.R @ b
        saa, sbb, sab = self.B @ (r * r), self.R2 @ b, self.R @ r
        with np.errstate(divide="ignore", invalid="ignore"):
            cov = sab - sa * sb / n
            va, vb = saa - sa * sa / n, sbb - sb * sb / n
            sim = np.where((n >= 2) & (va > 1e-9) & (vb > 1e-9), cov / np.sqrt(va * vb), 0.0)
        return sim.astype(np.float32), n


def pearson_bruteforce(ratings, a, b):
    """Pearson theo đúng công thức slide bằng pandas, để kiểm tra UserData.pearson."""
    ra = ratings[ratings.userId == a].set_index("movieId").rating
    rb = ratings[ratings.userId == b].set_index("movieId").rating
    P = ra.index.intersection(rb.index)
    if len(P) < 2:
        return 0.0
    x, y = ra.loc[P] - ra.loc[P].mean(), rb.loc[P] - rb.loc[P].mean()
    den = np.sqrt((x ** 2).sum() * (y ** 2).sum())
    return float((x * y).sum() / den) if den > 1e-9 else 0.0


def user_knn_scores(data, sim, mean_a, ks):
    """Điểm mọi phim theo k láng giềng (trong số user đã chấm phim đó, sim > 0), mỗi k trong ks.
    Trả dict k -> (pred, total); pred = r̄_a + Σ sim·dev / Σ sim [L2 tr.17] (nan nếu không có láng giềng),
    total = Σ sim·r (ngoài slides)."""
    W = np.where(sim[:, None] > 0, sim[:, None] * data.B, 0.0).astype(np.float32)   # users x items
    kmax = max(ks)
    if W.shape[0] > kmax:
        top = np.argpartition(-W, kmax - 1, axis=0)[:kmax]
        W = np.take_along_axis(W, top, axis=0)
        D = np.take_along_axis(data.Dev, top, axis=0)
        R = np.take_along_axis(data.R, top, axis=0)
    else:
        D, R = data.Dev, data.R
    order = np.argsort(-W, axis=0, kind="stable")
    W, D, R = (np.take_along_axis(x, order, axis=0) for x in (W, D, R))
    cw, cwd, cwr = np.cumsum(W, 0), np.cumsum(W * D, 0), np.cumsum(W * R, 0)
    out = {}
    for k in ks:
        j = min(k, W.shape[0]) - 1
        with np.errstate(divide="ignore", invalid="ignore"):
            pred = np.where(cw[j] > 0, mean_a + cwd[j] / cw[j], np.nan)
        out[k] = (pred, cwr[j])
    return out


class UserKNN:
    """Gợi ý user-user cho evaluate(), cache mọi biến thể (sig, k, kiểu điểm) theo user.
    sig = 0: Pearson thuần; sig = 50: significance weighting min(|P|, 50)/50."""

    def __init__(self, data, train, sigs=(0, 50), ks=(20, 50), fallback=None):
        self.data = data
        self.hist = {u: (g.movieId.to_numpy(), g.rating.to_numpy(np.float32))
                     for u, g in train.groupby("userId")}
        self.sigs, self.ks, self.fallback = tuple(sigs), tuple(ks), fallback
        self.cache, self.n_fallback = {}, {}

    def variants(self):
        return [(s, k, kind) for s in self.sigs for k in self.ks for kind in ("pred", "tổng")]

    def prefill(self, users, seen, kk, data):
        for u in users:
            self.cache[(u, frozenset(seen[u]), kk)] = self._compute(u, seen[u], kk, data)

    def _compute(self, u, seen, kk, data=None):
        from item_cf import top_k_from_scores
        data = data if data is not None else self.data
        mids, rr = self.hist.get(u, (np.array([], dtype=int), np.array([], dtype=np.float32)))
        r, b = data.target_vectors(mids, rr)
        base_sim, n = data.pearson(r, b)
        base_sim[data.users == u] = 0.0                            # không tự làm láng giềng của mình
        mean_a = float(rr.mean()) if len(rr) else 0.0
        allowed = ~np.isin(data.movie_ids, list(seen))
        fb = self.fallback(u) if callable(self.fallback) else self.fallback
        out = {}
        for s in self.sigs:
            sim = base_sim * np.minimum(n, s) / s if s else base_sim
            sc = user_knn_scores(data, sim, mean_a, self.ks) if b.any() else None
            for k in self.ks:
                for kind in ("pred", "tổng"):
                    recs = []
                    if sc is not None:
                        pred, total = sc[k]
                        score = pred if kind == "pred" else np.where(total > 0, total, np.nan)
                        recs = top_k_from_scores(score, total, allowed, data.movie_ids, kk)
                    if len(recs) < kk:
                        key = (s, k, kind)
                        self.n_fallback[key] = self.n_fallback.get(key, 0) + 1
                        if fb is not None:
                            have = set(recs)
                            recs += [m for m in fb if m not in seen and m not in have][: kk - len(recs)]
                    out[(s, k, kind)] = recs
        return out

    def make(self, variant):
        def recommend(u, seen, k):
            key = (u, frozenset(seen), k)
            if key not in self.cache:
                self.cache[key] = self._compute(u, seen, k)
            return self.cache[key][variant]
        return recommend
