"""Ngày 12 đến 13: lọc cộng tác item-item [L2 tr.21 đến 24], tự viết bằng numpy.

Độ tương đồng: cosine hiệu chỉnh [L2 tr.21], [L4 tr.14]
    sim(a, b) = Σ_{u∈U} (r_ua − r̄_u)(r_ub − r̄_u) / ( sqrt(Σ_{u∈U} (r_ua − r̄_u)²) · sqrt(Σ_{u∈U} (r_ub − r̄_u)²) )
    U = các user chấm cả a và b; r̄_u = trung bình mọi rating của u trong dữ liệu dùng để tính.
    Lưu ý: cả hai tổng ở mẫu cũng chỉ chạy trên U (đúng như slide), nên không phải cosine của hai cột
    đã trừ trung bình (cosine thường chia cho chuẩn trên mọi user của từng cột).
Tiền xử lý như Amazon [L2 tr.23]: tính trước mọi cặp; giảm bộ nhớ bằng ngưỡng tối thiểu số người chấm
chung (co-ratings) và giới hạn số láng giềng [L2 tr.24].

Dự đoán [L2 tr.22]: pred(u, p) = Σ_i sim(i, p)·r_ui / Σ_i sim(i, p), i chạy trên k láng giềng của p
trong số phim u đã chấm (k phim u đã chấm giống p nhất, chỉ lấy sim > 0 và co-ratings >= min_co).
Biến thể "tổng" (ngoài slides, dạng top-N item-based của Deshpande và Karypis 2004): điểm = Σ_i sim(i, p)·r_ui,
không chia mẫu, nên phim có nhiều láng giềng mạnh trong lịch sử của u được đẩy lên.
"""
import numpy as np


class ItemSim:
    """Ma trận cosine hiệu chỉnh S (N x N, float32, đường chéo = 0) và số người chấm chung C (uint16)."""

    def __init__(self, ratings):
        self.movie_ids = np.sort(ratings.movieId.unique())
        self.index = {m: i for i, m in enumerate(self.movie_ids)}
        users = np.sort(ratings.userId.unique())
        ui = np.searchsorted(users, ratings.userId.to_numpy())
        ii = np.searchsorted(self.movie_ids, ratings.movieId.to_numpy())
        R = np.zeros((len(users), len(self.movie_ids)), dtype=np.float32)
        B = np.zeros_like(R)
        R[ui, ii] = ratings.rating.to_numpy()
        B[ui, ii] = 1.0
        mean_u = R.sum(1) / B.sum(1)
        Rc = (R - mean_u[:, None]) * B                       # r_ua − r̄_u, 0 nếu u chưa chấm a
        num = Rc.T @ Rc                                      # Σ_{u∈U} (r_ua − r̄_u)(r_ub − r̄_u)
        Q = np.sqrt((Rc * Rc).T @ B)                         # Q[a, b] = sqrt(Σ_{u chấm b} (r_ua − r̄_u)²)
        den = Q * Q.T                                        # chỉ những u chấm cả a và b
        del Q
        with np.errstate(divide="ignore", invalid="ignore"):
            S = np.where(den > 1e-9, num / den, 0.0).astype(np.float32)
        del num, den
        np.fill_diagonal(S, 0.0)
        self.S = S
        C = B.T @ B
        np.fill_diagonal(C, 0.0)
        self.C = C.astype(np.uint16)
        self.n_users = len(users)

    def sim(self, a, b):
        i, j = self.index[a], self.index[b]
        return float(self.S[i, j]), int(self.C[i, j])

    def neighbors(self, movie_id, k=10, min_co=1):
        """k phim giống movie_id nhất (sim > 0, co-ratings >= min_co): list (movieId, sim, co)."""
        i = self.index[movie_id]
        s = np.where(self.C[i] >= min_co, self.S[i], -np.inf)
        out = []
        for j in np.argsort(-s, kind="stable")[:k]:
            if s[j] <= 0:
                break
            out.append((int(self.movie_ids[j]), float(s[j]), int(self.C[i, j])))
        return out


def adjusted_cosine_bruteforce(ratings, a, b):
    """Tính lại sim(a, b) bằng vòng lặp theo đúng công thức slide, để kiểm tra ItemSim."""
    mean_u = ratings.groupby("userId").rating.mean()
    ra = ratings[ratings.movieId == a].set_index("userId").rating
    rb = ratings[ratings.movieId == b].set_index("userId").rating
    U = ra.index.intersection(rb.index)
    if len(U) == 0:
        return 0.0, 0
    x = ra.loc[U] - mean_u.loc[U]
    y = rb.loc[U] - mean_u.loc[U]
    den = np.sqrt((x ** 2).sum()) * np.sqrt((y ** 2).sum())
    return (float((x * y).sum() / den) if den > 1e-9 else 0.0), len(U)


def item_knn_scores(sim, rated_idx, r, min_co, ks):
    """Điểm cho mọi phim p theo k láng giềng (trong số phim u đã chấm) với mỗi k trong ks.
    Trả dict k -> (wavg, total): wavg = Σ sim·r / Σ sim [L2 tr.22] (nan nếu không có láng giềng),
    total = Σ sim·r (ngoài slides)."""
    W = sim.S[rated_idx]                                     # n x N
    W = np.where((sim.C[rated_idx] >= min_co) & (W > 0), W, 0.0).astype(np.float32)
    kmax = max(ks)
    if len(rated_idx) > kmax:
        top = np.argpartition(-W, kmax - 1, axis=0)[:kmax]   # kmax hàng lớn nhất của mỗi cột
        W = np.take_along_axis(W, top, axis=0)
        R = r[top]
    else:
        R = np.broadcast_to(r[:, None], W.shape)
    order = np.argsort(-W, axis=0, kind="stable")            # sắp láng giềng giảm dần theo sim
    W = np.take_along_axis(W, order, axis=0)
    R = np.take_along_axis(R, order, axis=0)
    cw, cwr = np.cumsum(W, axis=0), np.cumsum(W * R, axis=0)
    out = {}
    for k in ks:
        j = min(k, W.shape[0]) - 1
        with np.errstate(divide="ignore", invalid="ignore"):
            wavg = np.where(cw[j] > 0, cwr[j] / cw[j], np.nan)
        out[k] = (wavg, cwr[j])
    return out


def top_k_from_scores(score, tie, allowed, movie_ids, k):
    """Xếp theo score giảm dần, bằng điểm thì theo tie giảm dần, rồi theo movieId; chỉ phim allowed
    và có score hữu hạn. Trả list movieId (có thể ít hơn k)."""
    ok = allowed & np.isfinite(score)
    idx = np.flatnonzero(ok)
    if len(idx) == 0:
        return []
    o = np.lexsort((movie_ids[idx], -tie[idx], -score[idx]))[:k]
    return movie_ids[idx[o]].tolist()


class ItemKNN:
    """Gợi ý item-item cho evaluate(): tính một lần cho mỗi user mọi biến thể (min_co, k, kiểu điểm),
    cache lại; make(variant) trả hàm recommend(u, seen, k).
    candidate_mask: hàm u -> mảng bool theo sim.movie_ids (None = mọi phim trong sim).
    fallback: list hoặc hàm u -> list, dùng để lấp chỗ khi có ít hơn k phim có điểm."""

    def __init__(self, sim, train, min_cos=(1, 5, 20), ks=(20, 30, 50), candidate_mask=None,
                 fallback=None, sim_for_user=None):
        self.sim_for_user = sim_for_user or (lambda u: sim)
        self.hist = {u: (g.movieId.to_numpy(), g.rating.to_numpy(np.float32))
                     for u, g in train.groupby("userId")}
        self.min_cos, self.ks = tuple(min_cos), tuple(ks)
        self.candidate_mask, self.fallback = candidate_mask, fallback
        self.cache, self.n_fallback = {}, {}

    def variants(self):
        return [(mc, k, kind) for mc in self.min_cos for k in self.ks for kind in ("wavg", "tổng")]

    def prefill(self, users, seen, kk, sim):
        """Tính sẵn cho các user dùng chung một ma trận sim (cách chấm theo từng user: mỗi quý một
        ma trận, tính xong thì bỏ để tiết kiệm bộ nhớ). seen: dict u -> set."""
        for u in users:
            self.cache[(u, frozenset(seen[u]), kk)] = self._compute(u, seen[u], kk, sim)

    def _compute(self, u, seen, kk, sim=None):
        sim = sim if sim is not None else self.sim_for_user(u)
        mids, r = self.hist.get(u, (np.array([], dtype=int), np.array([], dtype=np.float32)))
        keep = np.array([m in sim.index for m in mids], dtype=bool)
        rated_idx = np.array([sim.index[m] for m in mids[keep]], dtype=int)
        r = r[keep]
        allowed = ~np.isin(sim.movie_ids, list(seen))
        if self.candidate_mask is not None:
            allowed &= self.candidate_mask(u, sim)
        fb = self.fallback(u) if callable(self.fallback) else self.fallback
        out = {}
        for mc in self.min_cos:
            sc = item_knn_scores(sim, rated_idx, r, mc, self.ks) if len(rated_idx) else None
            for k in self.ks:
                for kind in ("wavg", "tổng"):
                    if sc is None:
                        recs = []
                    else:
                        wavg, total = sc[k]
                        score = wavg if kind == "wavg" else np.where(total > 0, total, np.nan)
                        recs = top_k_from_scores(score, total, allowed, sim.movie_ids, kk)
                    if len(recs) < kk:
                        key = (mc, k, kind)
                        self.n_fallback[key] = self.n_fallback.get(key, 0) + 1
                        if fb is not None:
                            have = set(recs)
                            recs += [m for m in fb if m not in seen and m not in have][: kk - len(recs)]
                    out[(mc, k, kind)] = recs
        return out

    def make(self, variant):
        def recommend(u, seen, k):
            key = (u, frozenset(seen), k)
            if key not in self.cache:          # evaluate() chạy từng hệ thống qua mọi user: giữ hết
                self.cache[key] = self._compute(u, seen, k)
            return self.cache[key][variant]
        return recommend
