"""E21 (Ngày 19): user mới (cold start phía user) [L2 tr.25]: ALS so với popularity khi user chỉ có ít rating;
đề xuất fallback theo lai chuyển dịch [L7 tr.14].

Chạy: MPLBACKEND=Agg .venv/bin/python mvp2_coldstart_user.py
Mọi user trong per_user_time_split có >= 16 rating train (MovieLens giữ user >= 20 rating), nên không có user
mới thật ở cách chấm (c). Mô phỏng: hệ thống chỉ biết n rating ĐẦU TIÊN (theo thời gian) của user,
n ∈ {0, 1, 2, 3, 5, 10, 20, toàn bộ}. Đáp án = test thật (te9); bộ lọc `seen` theo train đầy đủ như E20, để
chỉ đo ảnh hưởng của "hệ thống biết ít về user". Không rò rỉ: mô hình / ma trận sim theo đầu quý <= t_u (E18).
Hệ thống: popularity, Bayes m = 100 (không cá nhân hóa, theo thời điểm); ALS "thích" 32 factors (fold-in từ n
rating, 5 seed); item-item co ≥ 20, k = 30, tổng (E13); Rocchio chỉ thể loại (E12).
Fallback đề xuất (lai chuyển dịch): dùng ALS nếu trong n rating có >= T phim thích, ngược lại Bayes; T ∈ {1, 3, 5, 10}.
"""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import load, evaluate, per_user_time_split, cluster_bootstrap, POSITIVE
from baselines import bayes_ranking
from content import ContentModel, make_rocchio
from item_cf import ItemSim, ItemKNN
from mf import Interactions, ALSRecommender, history_of

NS = (0, 1, 2, 3, 5, 10, 20, None)          # None = toàn bộ train của user
SEEDS = (0, 1, 2, 3, 4)
TS = (1, 3, 5, 10)
ratings, movies = load()
cm = ContentModel(movies, use_tags=False)
first_seen = ratings.groupby("movieId").timestamp.min()
cand_time = first_seen.reindex(cm.movie_ids).fillna(np.inf).to_numpy()

tr9, te9 = per_user_time_split(ratings)
tr9 = tr9.sort_values(["userId", "timestamp", "movieId"], kind="stable")
print(f"E21 số rating train mỗi user (per_user): nhỏ nhất {tr9.groupby('userId').size().min()},"
      f" trung vị {tr9.groupby('userId').size().median():.0f}")
t_u = te9.groupby("userId").timestamp.min()
snap = (pd.to_datetime(t_u, unit="s").dt.to_period("Q").dt.start_time - pd.Timestamp(0)) // pd.Timedelta(seconds=1)
assert (snap <= t_u).all() and (snap > t_u - 92 * 86400).all()
seen9 = tr9.groupby("userId").movieId.apply(set).to_dict()
eval_users = sorted(set(te9[te9.rating >= POSITIVE].userId) & set(seen9))


def first_n(n):
    return tr9 if n is None else tr9.groupby("userId", sort=False).head(n)


def lab(n):
    return "toàn bộ" if n is None else str(n)


tr_n = {n: first_n(n) for n in NS}
hist_n = {n: history_of(tr_n[n]) for n in NS}
n_likes = {n: tr_n[n][tr_n[n].rating >= POSITIVE].groupby("userId").size() for n in NS}

likes = ratings[ratings.rating >= POSITIVE].sort_values("timestamp", kind="stable")
lt = likes.timestamp.to_numpy()
r_sorted = ratings.sort_values("timestamp", kind="stable")
rt = r_sorted.timestamp.to_numpy()
pop_cache, bayes_cache = {}, {}


def asof_pop(u):
    t = t_u[u]
    if t not in pop_cache:
        pop_cache[t] = likes.iloc[: np.searchsorted(lt, t, side="left")].movieId.value_counts().index.tolist()
    return pop_cache[t]


def asof_bayes(u):
    t = t_u[u]
    if t not in bayes_cache:
        bayes_cache[t] = bayes_ranking(r_sorted.iloc[: np.searchsorted(rt, t, side="left")], 100)
    return bayes_cache[t]


t_start = time.perf_counter()
lists = {}                                                 # (n, seed, u) -> top-10 ALS
ik = {n: ItemKNN(None, tr_n[n] if len(tr_n[n]) else tr9.iloc[:0], (20,), (30,), fallback=asof_pop) for n in NS}
for s_, us in pd.Series(eval_users, index=snap.loc[eval_users].to_numpy()).groupby(level=0):
    before = r_sorted.iloc[: np.searchsorted(rt, s_, side="left")]
    sim = ItemSim(before)
    for n in NS:
        ik[n].prefill(us.tolist(), seen9, 10, sim)
    inter = Interactions(before, "thích")
    for seed in SEEDS:
        rec = ALSRecommender(inter, {}, factors=32, seed=seed, fallback=asof_pop)
        for n in NS:
            rec.history = hist_n[n]
            for u in us:
                lists[(n, seed, u)] = rec(u, seen9[u], 10)
print(f"E21 huấn luyện và xếp hạng xong trong {time.perf_counter() - t_start:.0f} s")

rows = []
for n in NS:
    systems = {"popularity": lambda u, seen, k: [m for m in asof_pop(u) if m not in seen][:k],
               "Bayes m=100": lambda u, seen, k: [m for m in asof_bayes(u) if m not in seen][:k],
               "item-item": ik[n].make((20, 30, "tổng")),
               "Rocchio thể loại": make_rocchio(cm, tr_n[n], candidate_mask=lambda u: cand_time < t_u[u],
                                                fallback=asof_pop)}
    for seed in SEEDS:
        systems[f"ALS seed {seed}"] = (lambda n_, s_: (lambda u, seen, k: lists[(n_, s_, u)][:k]))(n, seed)
        for T in TS:
            def sw(u, seen, k, n_=n, s_=seed, T_=T):
                if n_likes[n_].get(u, 0) >= T_:
                    return lists[(n_, s_, u)][:k]
                return [m for m in asof_bayes(u) if m not in seen][:k]
            systems[f"chuyển dịch T={T} seed {seed}"] = sw
    for name, fn in systems.items():
        res = evaluate(fn, tr9, te9)
        rows.append(pd.DataFrame({"n": lab(n), "system": name, "user": res["users"], "recall": res["recalls"],
                                  "ndcg": res["ndcgs"]}))
df = pd.concat(rows, ignore_index=True)
df["base"] = df.system.str.replace(r" seed \d$", "", regex=True)
avg = df.groupby(["n", "base", "user"])[["recall", "ndcg"]].mean().reset_index()

print("\nE21 tỉ lệ user có >= 1 phim thích trong n rating đầu: "
      + ", ".join(f"n={lab(n)}: {(n_likes[n].reindex(eval_users).fillna(0) >= 1).mean():.0%}" for n in NS))
order = ["popularity", "Bayes m=100", "Rocchio thể loại", "item-item", "ALS"] + [f"chuyển dịch T={T}" for T in TS]
summary = {}
print("\nE21 Recall@10 [CI 95%] theo n (số rating hệ thống biết về user); ALS: TB 5 seed ± độ lệch chuẩn;"
      " chênh so với popularity [CI 95%]")
for n in NS:
    L = lab(n)
    d0 = avg[avg.n == L]
    pop = d0[d0.base == "popularity"].set_index("user").recall
    bay = d0[d0.base == "Bayes m=100"].set_index("user").recall
    print(f"\n-- n = {L}: {len(pop)} user")
    for name in order:
        d = d0[d0.base == name]
        m, lo, hi = cluster_bootstrap(d.rename(columns={"recall": "value"}))
        dm, dlo, dhi = cluster_bootstrap((d.set_index("user").recall - pop).rename("value").reset_index())
        bm, blo, bhi = cluster_bootstrap((d.set_index("user").recall - bay).rename("value").reset_index())
        summary[(L, name)] = (m, lo, hi)
        sd = ""
        if name == "ALS" or name.startswith("chuyển"):
            s = df[(df.n == L) & (df.base == name)].groupby("system").recall.mean()
            sd = f" ± {s.std(ddof=1):.4f}"
        print(f"   {name:18s} recall {m:.4f}{sd} [{lo:.4f}, {hi:.4f}]  ndcg {d.ndcg.mean():.4f}"
              + ("" if name == "popularity" else f" | − pop {dm:+.4f} [{dlo:+.4f}, {dhi:+.4f}]")
              + ("" if name in ("popularity", "Bayes m=100") else f" | − Bayes {bm:+.4f} [{blo:+.4f}, {bhi:+.4f}]"))

# ---------- Hình ----------
fig, axes = plt.subplots(1, 2, figsize=(15, 4.8))
xs = np.arange(len(NS))
COL = {"popularity": "0.6", "Bayes m=100": "0.3", "Rocchio thể loại": "C1", "item-item": "C2", "ALS": "C0"}
for ax, names, title in [(axes[0], list(COL), "Từng hệ thống"),
                         (axes[1], ["Bayes m=100", "ALS"] + [f"chuyển dịch T={T}" for T in TS],
                          "Lai chuyển dịch: ALS nếu ≥ T phim thích, ngược lại Bayes")]:
    for i, name in enumerate(names):
        v = [summary[(lab(n), name)] for n in NS]
        m = np.array([x[0] for x in v])
        col = COL.get(name, f"C{3 + i}")
        ls = "--" if name in ("popularity", "Bayes m=100") else "-"
        ax.errorbar(xs + (i - len(names) / 2) * 0.04, m, yerr=[m - [x[1] for x in v], [x[2] for x in v] - m],
                    fmt="o" + ls, color=col, capsize=2, lw=2 if ls == "-" else 1.5, ms=5, label=name)
    ax.set_xticks(xs, [lab(n) for n in NS])
    ax.set_xlabel("n = số rating đầu tiên của user mà hệ thống biết")
    ax.set_ylabel("Recall@10, (c) từng user (CI 95%)")
    ax.set_title(title)
    ax.legend(frameon=False, fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
fig.suptitle("E21: user mới (cold start phía user); nét đứt = không cá nhân hóa")
plt.tight_layout()
plt.savefig("Figure/e21_coldstart_user.png", dpi=150)
plt.close(fig)
