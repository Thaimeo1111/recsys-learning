"""E22 (Ngày 20): tầng retrieval bằng faiss trên vector item ALS; Recall@K của các nguồn ứng viên.

Chạy: MPLBACKEND=Agg .venv/bin/python mvp3_retrieval.py
1. Index faiss (flat chính xác, HNSW, IVF) từ vector item ALS "thích" 32 factors; truy vấn = vector user fold-in.
   Kiểm: flat trùng hoàn toàn top-200 tính bằng numpy; mỗi user nhận đúng 200 ứng viên chưa xem.
   Đo: phần trùng top-200 của HNSW / IVF so với flat; thời gian dựng index và truy vấn.
2. Recall@K (K = 10, 50, 100, 200, 500) của các nguồn ứng viên: ALS (faiss flat, 5 seed), popularity, Bayes m = 100,
   item-item co ≥ 20, k = 30, tổng, BPR 64 ((b), 5 seed); ghép ALS + Bayes và ALS + Bayes + item-item (lấy xen kẽ,
   bỏ trùng). Cách chấm: (b) gộp 7 mốc; (c) từng user không rò rỉ (mô hình theo đầu quý <= t_u).
   Trần: tỉ lệ phim thích trong test có cột trong ma trận train (retrieval nào cũng không lấy được phim ngoài).
"""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import load, evaluate, per_user_time_split, rolling_windows, cluster_bootstrap, POSITIVE
from baselines import popularity_ranking, bayes_ranking
from item_cf import ItemSim, ItemKNN
from mf import Interactions, ALSRecommender, BPRRecommender, history_of
from retrieval import ItemIndex, exact_top

KS = (10, 50, 100, 200, 500)
KMAX = max(KS)
SEEDS = (0, 1, 2, 3, 4)
ratings, movies = load()


def interleave(lists, k):
    """Lấy xen kẽ từ các danh sách (đầu mỗi danh sách trước), bỏ trùng, tới khi đủ k."""
    out, seen_ = [], set()
    for i in range(max(len(x) for x in lists)):
        for x in lists:
            if i < len(x) and x[i] not in seen_:
                seen_.add(x[i])
                out.append(x[i])
                if len(out) == k:
                    return out
    return out


def als_lists(rec, index, users, seen, fb):
    out = {}
    for u in users:
        x, n = rec.user_vector(u)
        out[u] = index.search(x, seen[u], KMAX) if n else [m for m in fb(u) if m not in seen[u]][:KMAX]
    return out


# ---------- 1. faiss: đúng, đủ 200, gần đúng và thời gian (toàn bộ dữ liệu, seed 0) ----------
inter_all, hist_all = Interactions(ratings, "thích"), history_of(ratings)
rec_all = ALSRecommender(inter_all, hist_all, factors=32, seed=0)
seen_all = ratings.groupby("userId").movieId.apply(set).to_dict()
users_all = sorted(seen_all)
idx, build = {}, {}
for kind in ("flat", "hnsw", "ivf"):
    t0 = time.perf_counter()
    idx[kind] = ItemIndex(rec_all.Y, inter_all.items, kind)
    build[kind] = time.perf_counter() - t0
X = {u: rec_all.user_vector(u)[0] for u in users_all}
res, qtime = {}, {}
for kind in idx:
    t0 = time.perf_counter()
    res[kind] = {u: idx[kind].search(X[u], seen_all[u], 200) for u in users_all}
    qtime[kind] = (time.perf_counter() - t0) / len(users_all) * 1000
t0 = time.perf_counter()
ex = {u: exact_top(rec_all.Y, inter_all.items, X[u], seen_all[u], 200) for u in users_all}
qtime["numpy"] = (time.perf_counter() - t0) / len(users_all) * 1000
assert all(len(res["flat"][u]) == 200 for u in users_all), "mỗi user phải có đúng 200 ứng viên"
assert all(not (set(res["flat"][u]) & seen_all[u]) for u in users_all), "không được có phim đã xem"
same = np.mean([len(set(res["flat"][u]) & set(ex[u])) / 200 for u in users_all])
print(f"E22 faiss trên toàn bộ dữ liệu: {len(inter_all.items)} phim × 32 chiều, {len(users_all)} user;"
      f" mọi user nhận đúng 200 ứng viên chưa xem")
print(f"   flat so với numpy: trùng {same:.4f} top-200 (1 = giống hệt)")
for kind in ("hnsw", "ivf"):
    ov = np.mean([len(set(res[kind][u]) & set(res["flat"][u])) / 200 for u in users_all])
    print(f"   {kind}: trùng {ov:.4f} top-200 của flat")
print("   dựng index (ms): " + ", ".join(f"{k} {v * 1000:.1f}" for k, v in build.items())
      + "; truy vấn (ms/user): " + ", ".join(f"{k} {v:.2f}" for k, v in qtime.items()))

# ---------- 2. Recall@K các nguồn ----------
rows = []


def add_rows(lists_by_src, train, test, part, proto):
    for src, lists in lists_by_src.items():
        for K in KS:
            fn = (lambda L, K_: (lambda u, seen, k: L[u][:K_]))(lists, K)
            r = evaluate(fn, train, test, k=K)
            rows.append(pd.DataFrame({"protocol": proto, "source": src, "K": K, "part": part,
                                      "user": r["users"], "recall": r["recalls"]}))


ceil_rows = []
t_start = time.perf_counter()
for lab, a, b in rolling_windows(ratings):
    users = sorted(set(b[b.rating >= POSITIVE].userId) & set(a.userId))
    seen = a.groupby("userId").movieId.apply(set).to_dict()
    pop, bay = popularity_ranking(a), bayes_ranking(a, 100)
    fb = lambda u: pop
    inter, hist = Interactions(a, "thích"), history_of(a)
    src = {"popularity": {u: [m for m in pop if m not in seen[u]][:KMAX] for u in users},
           "Bayes m=100": {u: [m for m in bay if m not in seen[u]][:KMAX] for u in users}}
    ik = ItemKNN(ItemSim(a), a, (20,), (30,), fallback=pop)
    src["item-item"] = {u: ik.make((20, 30, "tổng"))(u, seen[u], KMAX) for u in users}
    for s in SEEDS:
        rec = ALSRecommender(inter, hist, factors=32, seed=s, fallback=pop)
        als = als_lists(rec, ItemIndex(rec.Y, inter.items, "flat"), users, seen, fb)
        src[f"ALS seed {s}"] = als
        src[f"ALS + Bayes seed {s}"] = {u: interleave([als[u], src["Bayes m=100"][u]], KMAX) for u in users}
        src[f"ALS + Bayes + item-item seed {s}"] = {
            u: interleave([als[u], src["Bayes m=100"][u], src["item-item"][u]], KMAX) for u in users}
        bpr = BPRRecommender(inter, factors=64, seed=s, fallback=pop)
        src[f"BPR seed {s}"] = {u: bpr(u, seen[u], KMAX) for u in users}
    add_rows(src, a, b, lab, "(b) gộp 7 mốc")
    liked = b[(b.rating >= POSITIVE) & b.userId.isin(users)]
    ceil_rows.append(pd.DataFrame({"protocol": "(b) gộp 7 mốc", "in": liked.movieId.isin(inter.iidx).to_numpy()}))

tr9, te9 = per_user_time_split(ratings)
t_u = te9.groupby("userId").timestamp.min()
snap = (pd.to_datetime(t_u, unit="s").dt.to_period("Q").dt.start_time - pd.Timestamp(0)) // pd.Timedelta(seconds=1)
assert (snap <= t_u).all() and (snap > t_u - 92 * 86400).all()
likes = ratings[ratings.rating >= POSITIVE].sort_values("timestamp", kind="stable")
lt = likes.timestamp.to_numpy()
r_sorted = ratings.sort_values("timestamp", kind="stable")
rt = r_sorted.timestamp.to_numpy()
seen9 = tr9.groupby("userId").movieId.apply(set).to_dict()
hist9 = history_of(tr9)
eval_users = sorted(set(te9[te9.rating >= POSITIVE].userId) & set(seen9))
src = {k: {} for k in ["popularity", "Bayes m=100", "item-item"]
       + [f"{n} seed {s}" for n in ("ALS", "ALS + Bayes", "ALS + Bayes + item-item") for s in SEEDS]}
ik9 = ItemKNN(None, tr9, (20,), (30,))
in_ceil = []
for s_, us in pd.Series(eval_users, index=snap.loc[eval_users].to_numpy()).groupby(level=0):
    before = r_sorted.iloc[: np.searchsorted(rt, s_, side="left")]
    us = us.tolist()
    t = s_
    pop = likes.iloc[: np.searchsorted(lt, t, side="left")].movieId.value_counts().index.tolist()
    bay = bayes_ranking(before, 100)                     # theo đầu quý (thận trọng; E18 dùng t_u)
    fb = lambda u, p=pop: p
    ik9.fallback = pop
    ik9.prefill(us, seen9, KMAX, ItemSim(before))
    inter = Interactions(before, "thích")
    for u in us:
        src["popularity"][u] = [m for m in pop if m not in seen9[u]][:KMAX]
        src["Bayes m=100"][u] = [m for m in bay if m not in seen9[u]][:KMAX]
        src["item-item"][u] = ik9.make((20, 30, "tổng"))(u, seen9[u], KMAX)
    for s in SEEDS:
        rec = ALSRecommender(inter, hist9, factors=32, seed=s)
        als = als_lists(rec, ItemIndex(rec.Y, inter.items, "flat"), us, seen9, fb)
        for u in us:
            src[f"ALS seed {s}"][u] = als[u]
            src[f"ALS + Bayes seed {s}"][u] = interleave([als[u], src["Bayes m=100"][u]], KMAX)
            src[f"ALS + Bayes + item-item seed {s}"][u] = interleave(
                [als[u], src["Bayes m=100"][u], src["item-item"][u]], KMAX)
    liked = te9[(te9.rating >= POSITIVE) & te9.userId.isin(us)]
    in_ceil.append(liked.movieId.isin(inter.iidx).to_numpy())
add_rows(src, tr9, te9, "", "(c) từng user")
ceil_rows.append(pd.DataFrame({"protocol": "(c) từng user", "in": np.concatenate(in_ceil)}))
print(f"\nE22 dựng ứng viên xong trong {time.perf_counter() - t_start:.0f} s")

ceil = pd.concat(ceil_rows).groupby("protocol")["in"].mean()
print("E22 trần: tỉ lệ lượt thích trong test là phim có cột trong ma trận train: "
      + ", ".join(f"{p} {v:.1%}" for p, v in ceil.items()))

df = pd.concat(rows, ignore_index=True)
df["base"] = df.source.str.replace(r" seed \d$", "", regex=True)
avg = df.groupby(["protocol", "base", "K", "part", "user"]).recall.mean().reset_index()
summary = {}
ORDER = ["popularity", "Bayes m=100", "item-item", "ALS", "BPR", "ALS + Bayes", "ALS + Bayes + item-item"]
for proto in df.protocol.unique():
    print(f"\n-- {proto}: Recall@K [CI 95% ở K = 200]; nguồn có seed: TB 5 seed (± độ lệch chuẩn ở K = 200)")
    d0 = avg[avg.protocol == proto]
    ref = d0[(d0.base == "ALS") & (d0.K == 200)].set_index(["part", "user"]).recall
    for name in ORDER:
        d = d0[d0.base == name]
        if d.empty:
            continue
        cells = []
        for K in KS:
            m, lo, hi = cluster_bootstrap(d[d.K == K].rename(columns={"recall": "value"}))
            summary[(proto, name, K)] = (m, lo, hi)
            cells.append(f"@{K} {m:.4f}" + (f" [{lo:.4f}, {hi:.4f}]" if K == 200 else ""))
        sd = df[(df.protocol == proto) & (df.base == name) & (df.K == 200)].groupby("source").recall.mean()
        extra = f" ± {sd.std(ddof=1):.4f}" if len(sd) > 1 else ""
        dd = (d[d.K == 200].set_index(["part", "user"]).recall - ref).rename("value").reset_index()
        dm, dlo, dhi = cluster_bootstrap(dd)
        print(f"   {name:25s} " + "  ".join(cells) + extra
              + ("" if name == "ALS" else f" | @200 − ALS {dm:+.4f} [{dlo:+.4f}, {dhi:+.4f}]"))

# ---------- Hình ----------
fig, axes = plt.subplots(1, 2, figsize=(15, 4.8))
COL = {"popularity": "0.6", "Bayes m=100": "0.3", "item-item": "C2", "ALS": "C0", "BPR": "C3",
       "ALS + Bayes": "C4", "ALS + Bayes + item-item": "C1"}
for ax, proto in zip(axes, ["(b) gộp 7 mốc", "(c) từng user"]):
    for name in ORDER:
        if (proto, name, 200) not in summary:
            continue
        m = np.array([summary[(proto, name, K)][0] for K in KS])
        lo = np.array([summary[(proto, name, K)][1] for K in KS])
        hi = np.array([summary[(proto, name, K)][2] for K in KS])
        ls = "--" if name in ("popularity", "Bayes m=100") else "-"
        ax.plot(KS, m, "o" + ls, color=COL[name], lw=2, ms=5, label=name)
        ax.fill_between(KS, lo, hi, color=COL[name], alpha=0.08)
    ax.axhline(ceil[proto], color="k", lw=1, ls=":", label="trần (phim có trong train)")
    ax.axvline(200, color="0.7", lw=1)
    ax.set_xscale("log")
    ax.set_xticks(KS, [str(k) for k in KS])
    ax.minorticks_off()
    ax.set_xlabel("K = số ứng viên mỗi user")
    ax.set_ylabel("Recall@K (vùng mờ: CI 95%)")
    ax.set_title(proto)
    ax.legend(frameon=False, fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
fig.suptitle("E22: Recall@K của tầng retrieval (đường dọc: K = 200); nét đứt = không cá nhân hóa")
plt.tight_layout()
plt.savefig("Figure/e22_retrieval.png", dpi=150)
plt.close(fig)
