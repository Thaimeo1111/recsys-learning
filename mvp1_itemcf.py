"""E13 (Ngày 12 đến 13): lọc cộng tác item-item với cosine hiệu chỉnh [L2 tr.21 đến 24].

Chạy: MPLBACKEND=Agg .venv/bin/python mvp1_itemcf.py
1. Ví dụ tính tay (3 user, 3 phim) so với item_cf.ItemSim; kiểm 30 cặp phim thật bằng vòng lặp.
2. Kiểm tay láng giềng của 5 phim quen thuộc, ngưỡng co-ratings 1 so với 20.
3. Bộ nhớ [L2 tr.24]: số cặp có sim khác 0, sau ngưỡng co-ratings, sau giới hạn số láng giềng.
4. Chấm top-10 như E12, ba cách: (a) time_split; (b) gộp 7 mốc; (c) theo từng user không rò rỉ
   (ma trận sim tính từ rating trước đầu quý <= t_u; mỗi quý một ma trận).
   Lưới: min_co ∈ {1, 5, 20} × k láng giềng ∈ {20, 30, 50} [L2 tr.22] × kiểu điểm
   {wavg: trung bình có trọng số [L2 tr.22]; tổng: Σ sim·r, ngoài slides}.
   Phim không có láng giềng nào trong lịch sử user thì không có điểm; thiếu chỗ thì lấp bằng popularity.
5. Theo nhóm lịch sử (P = 5), độ phủ, độ phổ biến và độ đa dạng trong danh sách [L2 tr.23].
"""
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import (load, time_split, evaluate, per_user_time_split, rolling_windows,
                    cluster_bootstrap, evaluate_fixed_relevant, HIST_BINS, HIST_LABELS, POSITIVE)
from baselines import standard_systems, popularity_ranking, bayes_ranking, window_ranking
from content import ContentModel
from item_cf import ItemSim, ItemKNN, adjusted_cosine_bruteforce

ratings, movies = load()
title = movies.set_index("movieId").title

# ---------- 1. Ví dụ tính tay ----------
# u1: a=5, b=4, c=3 (r̄=4; lệch +1, 0, −1)   u2: a=4, b=5, c=3 (r̄=4; lệch 0, +1, −1)   u3: a=2, b=1 (r̄=1.5; lệch +0.5, −0.5)
toy = pd.DataFrame({"userId": [1, 1, 1, 2, 2, 2, 3, 3], "movieId": [1, 2, 3, 1, 2, 3, 1, 2],
                    "rating": [5, 4, 3, 4, 5, 3, 2, 1.0]})
hand = {(1, 2): -0.25 / 1.25,                  # U = {1,2,3}: (1·0 + 0·1 + 0.5·(−0.5)) / (√1.25·√1.25)
        (1, 3): -1 / np.sqrt(2),               # U = {1,2}:   (1·(−1) + 0·(−1)) / (√1·√2)
        (2, 3): -1 / np.sqrt(2)}               # U = {1,2}:   (0·(−1) + 1·(−1)) / (√1·√2)
ts = ItemSim(toy)
for (a, b), v in hand.items():
    assert abs(ts.sim(a, b)[0] - v) < 1e-6 and abs(adjusted_cosine_bruteforce(toy, a, b)[0] - v) < 1e-12
# Nếu mẫu số tính trên mọi user chấm a (không chỉ U) thì sim(1, 3) = −1 / (√1.25·√2) = −0.632 ≠ −0.707
print("E13 ví dụ tay: sim(a,b) = −0.200, sim(a,c) = sim(b,c) = −0.707; ItemSim khớp")

tr, te = time_split(ratings)
t0 = time.perf_counter()
sim_a = ItemSim(tr)
t_sim_a = time.perf_counter() - t0
rng = np.random.default_rng(0)
top300 = tr.movieId.value_counts().index[:300].to_numpy()
err = 0.0
for _ in range(30):
    a, b = rng.choice(top300, 2, replace=False)
    x, y = sim_a.sim(a, b), adjusted_cosine_bruteforce(tr, a, b)
    assert x[1] == y[1]
    err = max(err, abs(x[0] - y[0]))
print(f"E13 30 cặp phim thật (train time_split): sai lệch lớn nhất so với vòng lặp {err:.1e}")

# ---------- 2. Kiểm tay láng giềng (toàn bộ rating, chỉ để minh họa, không chấm điểm) ----------
t0 = time.perf_counter()
sim_all = ItemSim(ratings)
t_sim_all = time.perf_counter() - t0
FAMILIAR = [1, 2571, 858, 1721, 4993]  # Toy Story, Matrix, Godfather, Titanic, LOTR 1
for mid in FAMILIAR:
    print(f"\nE13 láng giềng của {title[mid]}")
    for mc in (1, 20):
        nb = sim_all.neighbors(mid, k=5, min_co=mc)
        print(f"   min_co={mc:2d}: " + "; ".join(f"{title[m][:28]} ({s:.2f}, {c})" for m, s, c in nb))

# ---------- 3. Bộ nhớ [L2 tr.24] ----------
N = len(sim_all.movie_ids)
pairs = N * (N - 1)
nz = np.count_nonzero(sim_all.S)
print(f"\nE13 bộ nhớ, toàn bộ rating: N = {N} phim, N² − N = {pairs:,} cặp có thứ tự;"
      f" có ít nhất 1 người chấm chung: {np.count_nonzero(sim_all.C):,}; sim ≠ 0: {nz:,}")
for mc in (1, 5, 20):
    keep = (sim_all.C >= mc) & (sim_all.S > 0)
    per_item = keep.sum(1)
    print(f"   min_co={mc:2d}, sim > 0: {keep.sum():,} cặp ({keep.sum() / pairs:.2%});"
          f" giới hạn 50 láng giềng/phim: {np.minimum(per_item, 50).sum():,} cặp;"
          f" phim có ≥ 1 láng giềng: {(per_item > 0).sum()}")
print(f"E13 thời gian tính ma trận sim: train time_split {t_sim_a:.1f} s; toàn bộ {t_sim_all:.1f} s")
del sim_all

# ---------- 4. Chấm điểm ----------
MIN_COS, KS = (1, 5, 20), (20, 30, 50)
BASES = ["popularity", "bayes m=100", "khung 12 tháng"]


def vname(v):
    mc, k, kind = v
    return f"co≥{mc}, k={k}, {kind}"


def frame(res, name, part=""):
    return pd.DataFrame({"system": name, "part": part, "user": res["users"],
                         "recall": res["recalls"], "ndcg": res["ndcgs"]})


rows, fallbacks = [], {}
t_start = time.perf_counter()

# (a) time_split
knn = ItemKNN(sim_a, tr, MIN_COS, KS, fallback=popularity_ranking(tr))
systems = {b: f for b, f in standard_systems(tr).items() if b in BASES}
systems.update({vname(v): knn.make(v) for v in knn.variants()})
for name, fn in systems.items():
    rows.append(frame(evaluate(fn, tr, te), name).assign(protocol="(a) time_split"))
for v, n in knn.n_fallback.items():
    fallbacks[("(a) time_split", vname(v))] = n
VARIANTS = knn.variants()

# Chẩn đoán wavg (a): phim trong top-10 dựa trên bao nhiêu láng giềng, điểm dự đoán bao nhiêu
from item_cf import item_knn_scores
seen_a = tr.groupby("userId").movieId.apply(set).to_dict()
print("\nE13 chẩn đoán (a), co≥5, k=30: số láng giềng (sim > 0 trong lịch sử user) và điểm của phim top-10")
for kind in ("wavg", "tổng"):
    nnb, preds = [], []
    for u in te[te.rating >= POSITIVE].userId.unique():
        if u not in seen_a:
            continue
        g = tr[tr.userId == u]
        idx = np.array([sim_a.index[m] for m in g.movieId])
        r = g.rating.to_numpy(np.float32)
        W = np.where((sim_a.C[idx] >= 5) & (sim_a.S[idx] > 0), sim_a.S[idx], 0)
        wavg, total = item_knn_scores(sim_a, idx, r, 5, (30,))[30]
        for m in knn.make((5, 30, kind))(u, seen_a[u], 10):
            j = sim_a.index[m]
            nnb.append(min(30, int((W[:, j] > 0).sum())))
            preds.append(wavg[j])
    nnb, preds = np.array(nnb), np.array(preds)
    print(f"   {kind:5s}: số láng giềng trung vị {np.median(nnb):.0f}, tỉ lệ chỉ có 1 láng giềng"
          f" {np.mean(nnb == 1):.0%}; pred wavg TB {np.nanmean(preds):.2f}, tỉ lệ pred = 5.0"
          f" {np.mean(np.isclose(preds, 5.0)):.0%}")
del knn, sim_a

# (b) gộp 7 mốc
for lab, a, b in rolling_windows(ratings):
    knn = ItemKNN(ItemSim(a), a, MIN_COS, KS, fallback=popularity_ranking(a))
    systems = {x: f for x, f in standard_systems(a).items() if x in BASES}
    systems.update({vname(v): knn.make(v) for v in VARIANTS})
    for name, fn in systems.items():
        rows.append(frame(evaluate(fn, a, b), name, lab).assign(protocol="(b) gộp 7 mốc"))
    for v, n in knn.n_fallback.items():
        key = ("(b) gộp 7 mốc", vname(v))
        fallbacks[key] = fallbacks.get(key, 0) + n

# (c) theo từng user, không rò rỉ
tr9, te9 = per_user_time_split(ratings)
t_u = te9.groupby("userId").timestamp.min()
snap = (pd.to_datetime(t_u, unit="s").dt.to_period("Q").dt.start_time - pd.Timestamp(0)) // pd.Timedelta(seconds=1)
assert (snap <= t_u).all() and (snap > t_u - 92 * 86400).all()
likes = ratings[ratings.rating >= POSITIVE].sort_values("timestamp", kind="stable")
lt = likes.timestamp.to_numpy()
pop_cache = {}


def asof_pop(u):
    t = t_u[u]
    if t not in pop_cache:
        pop_cache[t] = likes.iloc[: np.searchsorted(lt, t, side="left")].movieId.value_counts().index.tolist()
    return pop_cache[t]


r_sorted = ratings.sort_values("timestamp", kind="stable")
rt = r_sorted.timestamp.to_numpy()
asof_rank = {}


def asof_rec(kind):
    def rec(u, seen, k):
        key = (kind, t_u[u])
        if key not in asof_rank:
            df = r_sorted.iloc[: np.searchsorted(rt, t_u[u], side="left")]
            asof_rank[key] = bayes_ranking(df, 100) if kind == "bayes" else window_ranking(df, 12)
        return [m for m in asof_rank[key] if m not in seen][:k]
    return rec


seen9 = tr9.groupby("userId").movieId.apply(set).to_dict()
eval_users = sorted(set(te9[te9.rating >= POSITIVE].userId) & set(seen9))
knn9 = ItemKNN(None, tr9, MIN_COS, KS, fallback=asof_pop)
t0 = time.perf_counter()
users_by_snap = pd.Series(eval_users, index=snap.loc[eval_users].to_numpy()).groupby(level=0)
for s, us in users_by_snap:
    sim = ItemSim(r_sorted.iloc[: np.searchsorted(rt, s, side="left")])
    knn9.prefill(us.tolist(), seen9, 10, sim)
    del sim
t_c = time.perf_counter() - t0
systems_c = {"popularity": lambda u, seen, k: [m for m in asof_pop(u) if m not in seen][:k],
             "bayes m=100": asof_rec("bayes"), "khung 12 tháng": asof_rec("window")}
systems_c.update({vname(v): knn9.make(v) for v in VARIANTS})
results_c = {}
for name, fn in systems_c.items():
    results_c[name] = res = evaluate(fn, tr9, te9)
    rows.append(frame(res, name).assign(protocol="(c) từng user"))
for v, n in knn9.n_fallback.items():
    fallbacks[("(c) từng user", vname(v))] = n

df = pd.concat(rows, ignore_index=True)
print(f"\nE13 chấm xong trong {time.perf_counter() - t_start:.0f} s; (c) dùng {users_by_snap.ngroups} ma trận"
      f" sim theo quý, tính và xếp hạng mất {t_c:.0f} s")
order = BASES + [vname(v) for v in VARIANTS]

print("\nE13 Recall@10 / NDCG@10 trung bình [CI 95% của Recall, bootstrap theo user]; fallback = số lượt"
      " user có < 10 phim có điểm (phải lấp bằng popularity)")
summary = {}
for proto in df.protocol.unique():
    d0 = df[df.protocol == proto]
    print(f"\n-- {proto}: {d0[d0.system == 'popularity'].shape[0]} lượt chấm,"
          f" {d0[d0.system == 'popularity'].user.nunique()} user")
    base = d0[d0.system == "popularity"].set_index(["part", "user"]).recall
    for name in order:
        d = d0[d0.system == name]
        m, lo, hi = cluster_bootstrap(d.rename(columns={"recall": "value"}))
        nd = d.ndcg.mean()
        diff = (d.set_index(["part", "user"]).recall - base).rename("value").reset_index()
        dm, dlo, dhi = cluster_bootstrap(diff)
        fb = fallbacks.get((proto, name), "")
        summary[(proto, name)] = (m, lo, hi, nd, dm, dlo, dhi)
        print(f"   {name:22s} recall {m:.4f} [{lo:.4f}, {hi:.4f}]  ndcg {nd:.4f}"
              + ("" if name == "popularity" else f" | − popularity {dm:+.4f} [{dlo:+.4f}, {dhi:+.4f}]")
              + (f" | fallback {fb}" if fb != "" else ""))

# ---------- 5. Nhóm lịch sử, độ phủ, đa dạng (cách chấm (c)) ----------
MAIN = [vname((5, 30, "wavg")), vname((5, 30, "tổng"))]   # chọn trước khi xem kết quả: giữa lưới
BEST = vname((20, 30, "tổng"))                             # chọn SAU khi xem bảng: tốt ở cả (b), (c)
pick = ["popularity", "khung 12 tháng"] + MAIN + [BEST]
print("\nE13 theo nhóm độ dài lịch sử, (c) từng user, cố định P = 5 phim thích (Recall@10 [CI 95%])")
hist = tr9.groupby("userId").size()
for name in pick:
    f = evaluate_fixed_relevant(systems_c[name], tr9, te9, n_rel=5)
    f["group"] = pd.cut(hist.loc[f.user].to_numpy(), HIST_BINS, labels=HIST_LABELS, right=False)
    cells = []
    for lab in HIST_LABELS:
        m, lo, hi = cluster_bootstrap(f[f.group == lab].rename(columns={"recall": "value"}))
        cells.append(f"{lab}: {m:.4f} [{lo:.4f}, {hi:.4f}]")
    print(f"   {name:22s} " + " | ".join(cells))

print("\nE13 đặc điểm danh sách, (c) từng user: độ phủ (số phim khác nhau), số rating TB của phim được"
      " gợi ý, độ giống thể loại trong danh sách (ILS: cosine TF-IDF thể loại TB giữa các cặp, ngoài slides)")
cm = ContentModel(movies, use_tags=False)
cnt = ratings.movieId.value_counts()
users9 = results_c["popularity"]["users"]


def ils(lst):
    X = cm.X[[cm.index[m] for m in lst]]
    G = X @ X.T
    n = len(lst)
    return (G.sum() - np.trace(G)) / (n * (n - 1)) if n > 1 else np.nan


for name in pick:
    recs = [systems_c[name](u, seen9[u], 10) for u in users9]
    flat = [m for r in recs for m in r]
    print(f"   {name:22s} độ phủ {len(set(flat))} phim; số rating TB {cnt.reindex(flat).mean():.0f};"
          f" ILS thể loại {np.nanmean([ils(r) for r in recs]):.3f}")
liked9 = tr9[tr9.rating >= POSITIVE].groupby("userId").movieId.apply(list)
print(f"   (tham chiếu) ILS của chính các phim user đã thích trong train, lấy 10 phim ngẫu nhiên:"
      f" {np.nanmean([ils(list(np.random.default_rng(int(u)).choice(liked9[u], 10, replace=False))) for u in users9 if u in liked9 and len(liked9[u]) >= 10]):.3f}")

# ---------- Hình ----------
fig, axes = plt.subplots(1, 3, figsize=(17, 6.2))
for ax, proto in zip(axes, df.protocol.unique()):
    vals = [summary[(proto, n)] for n in order]
    m = np.array([v[0] for v in vals])
    err = np.array([[v[0] - v[1] for v in vals], [v[2] - v[0] for v in vals]])
    colors = ["0.55"] * len(BASES) + [f"C{MIN_COS.index(v[0])}" for v in VARIANTS]
    alphas = [1] * len(BASES) + [1.0 if v[2] == "wavg" else 0.45 for v in VARIANTS]
    y = np.arange(len(order))[::-1]
    for yi, mi, e0, e1, c, a in zip(y, m, err[0], err[1], colors, alphas):
        ax.barh(yi, mi, color=c, alpha=a, xerr=[[e0], [e1]], capsize=2, height=0.75)
    ax.axvline(m[0], color="0.3", linestyle="--", linewidth=1)
    ax.set_yticks(y, order if ax is axes[0] else [""] * len(order))
    ax.set_xlabel("Recall@10 (thanh lỗi: CI 95%)")
    ax.set_title(proto)
    ax.spines[["top", "right"]].set_visible(False)
fig.suptitle("E13: item-item cosine hiệu chỉnh (màu: ngưỡng co-ratings 1 / 5 / 20; đậm = wavg [L2 tr.22],"
             " nhạt = tổng, ngoài slides) so với baseline (xám); nét đứt = popularity")
plt.tight_layout()
plt.savefig("Figure/e13_itemcf.png", dpi=150)
plt.close(fig)
