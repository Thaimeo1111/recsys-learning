"""Giai đoạn 3, tầng ranking: xếp lại ứng viên của tầng retrieval bằng lai song song có trọng số
[L7 tr.11 đến 13]: rec(u, i) = Σ_k β_k · rec_k(u, i). Hai tầng nối nhau là lai đường ống, thác nước
[L7 tr.16 đến 19].

Năm thành phần (mỗi thành phần chuẩn hóa min-max về [0, 1] trong tập ứng viên của từng user, để β so sánh được):
  "ALS"      : x_uᵀ y_i (fold-in [L3 tr.41]);
  "nội dung" : cosine giữa hồ sơ Rocchio (TB vector phim đã thích [L4 tr.18]) và phim; TF-IDF thể loại + thập kỷ (E16);
  "Bayes"    : (v·R + m·C) / (v + m), m = 100 (Ngày 3), không cá nhân hóa;
  "item-item": Σ sim·r trên k = 30 láng giềng co ≥ 20 trong lịch sử user (E13);
  "độ mới"   : 2^(−tuổi/10), tuổi = năm lúc gợi ý − năm phát hành (E16), không cá nhân hóa.
Ứng viên: xen kẽ ALS (faiss) + Bayes + item-item, bỏ trùng, K = 200 (E22). Có chế độ full=True: chấm mọi phim
(để so thời gian và chất lượng với chỉ chấm ứng viên).
"""
import numpy as np
import pandas as pd
from common import POSITIVE
from baselines import bayes_scores, movie_stats
from item_cf import ItemSim, item_knn_scores
from mf import Interactions, ALSRecommender, fold_in
from retrieval import ItemIndex

SOURCES = ("ALS", "nội dung", "Bayes", "item-item", "độ mới")


def interleave(lists, k):
    out, seen_ = [], set()
    for i in range(max((len(x) for x in lists), default=0)):
        for x in lists:
            if i < len(x) and x[i] not in seen_:
                seen_.add(x[i])
                out.append(x[i])
                if len(out) == k:
                    return out
    return out


def minmax(F):
    if F.size == 0:                       # không có ứng viên (user có đầu quý trước mọi rating)
        return F
    lo, hi = F.min(0), F.max(0)
    span = np.where(hi - lo > 1e-12, hi - lo, 1.0)
    return np.where(hi - lo > 1e-12, (F - lo) / span, 0.0)


class Context:
    """Mọi thứ học từ dữ liệu `before` (không rò rỉ): ALS (một seed), ma trận sim item-item, điểm Bayes, index."""

    def __init__(self, before, cm, years, year_now, seed=0, sim=None, factors=32):
        self.inter = Interactions(before, "thích")
        self.als = ALSRecommender(self.inter, {}, factors=factors, seed=seed)
        self.index = ItemIndex(self.als.Y, self.inter.items, "flat")
        self.sim = sim if sim is not None else ItemSim(before)
        st = movie_stats(before)
        b = bayes_scores(before, 100, st)
        self.bayes_rank = st.assign(score=b).sort_values(["score", "count"], ascending=False,
                                                         kind="stable").index.to_list()
        self.bayes = b.to_dict()
        self.bayes_c = float(before.rating.mean())
        self.cm, self.years, self.year_now = cm, years, year_now
        self.catalog = np.array(self.bayes_rank)            # mọi phim có rating trước mốc

    def features(self, mids, rr, seen, K=200, full=False):
        """Trả (danh sách ứng viên, ma trận đặc trưng thô len × 5). full=True: mọi phim trong catalog chưa xem."""
        mids, rr = np.asarray(mids), np.asarray(rr, dtype=np.float64)
        # ALS
        idx, conf = [], []
        for m, r in zip(mids, rr):
            j = self.inter.iidx.get(m)
            if j is not None and r >= POSITIVE:
                idx.append(j)
                conf.append(1.0 + self.als.alpha)
        x = fold_in(self.als.Y, np.array(idx, dtype=int), conf, self.als.reg) if idx else None
        # item-item trên mọi phim của ma trận sim
        rated = [(self.sim.index[m], r) for m, r in zip(mids, rr) if m in self.sim.index]
        if rated:
            ri = np.array([a for a, _ in rated])
            ii_total = item_knn_scores(self.sim, ri, np.array([b for _, b in rated], np.float32), 20, (30,))[30][1]
        else:
            ii_total = np.zeros(len(self.sim.movie_ids), np.float32)
        if full:
            cands = [m for m in self.catalog if m not in seen]
        else:
            als_list = self.index.search(x, seen, K) if x is not None else []
            bay_list = [m for m in self.bayes_rank if m not in seen][:K]
            order = np.argsort(-ii_total, kind="stable")
            ii_list = [int(self.sim.movie_ids[j]) for j in order[: K + len(seen)]
                       if ii_total[j] > 0 and self.sim.movie_ids[j] not in seen][:K]
            cands = interleave([als_list, bay_list, ii_list], K)
        cands = np.array(cands, dtype=np.int64)
        F = np.zeros((len(cands), len(SOURCES)))
        if x is not None:
            pos = np.array([self.inter.iidx.get(m, -1) for m in cands], dtype=np.int64)
            ok = pos >= 0
            F[ok, 0] = self.als.Y[pos[ok]] @ x
        liked = [self.cm.index[m] for m, r in zip(mids, rr) if r >= POSITIVE and m in self.cm.index]
        if liked:
            q = self.cm.X[liked].mean(0)
            F[:, 1] = self.cm.X[np.array([self.cm.index[m] for m in cands], dtype=np.int64)] @ q
        F[:, 2] = [self.bayes.get(m, self.bayes_c) for m in cands]
        spos = np.array([self.sim.index.get(m, -1) for m in cands], dtype=np.int64)
        ok = spos >= 0
        F[ok, 3] = ii_total[spos[ok]]
        age = np.clip(self.year_now - self.years.reindex(cands).to_numpy(), 0, None)
        F[:, 4] = np.where(np.isnan(age), 0.0, 2.0 ** (-age / 10.0))
        return cands, F


def rank_top(cands, Fn, beta, k=10):
    s = Fn @ np.asarray(beta, dtype=np.float64)
    o = np.lexsort((cands, -s))[:k]                          # bằng điểm: movieId nhỏ trước
    return cands[o].tolist()
