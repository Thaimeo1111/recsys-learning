"""E19 (Ngày 17): quét số factors 8, 16, 32, 64, 128 cho ALS "thích"; BPR [L3 tr.42 đến 47] cùng lưới.

Chạy: MPLBACKEND=Agg .venv/bin/python mvp2_factors.py
ALS: như E18 (λ = 0.1, α = 40, 15 vòng, fold-in), chế độ "thích", 5 seed; ba cách chấm (a), (b), (c).
BPR (`implicit`, lr 0.01, λ 0.01, 100 vòng, mặc định thư viện), cùng ma trận "thích", 5 seed; chỉ (a) và (b):
  BPR không có nghiệm đóng để fold-in, nên không chấm được cách (c) mà không rò rỉ (xem mf.BPRRecommender).
Thêm: theo nhóm độ dài lịch sử (cố định P = 5, (c), TB 5 seed) để kiểm giả thuyết E18 (nhóm ≥ 200 phim);
thời gian huấn luyện theo số factors.
Hình: Figure/e19_factors.png (plot.plot_metric_by_param, (c)); Figure/e19_factors_detail.png.
"""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import (load, time_split, evaluate, per_user_time_split, rolling_windows, cluster_bootstrap,
                    evaluate_fixed_relevant, HIST_BINS, HIST_LABELS, POSITIVE)
from baselines import popularity_ranking, make_recommender
from mf import Interactions, ALSRecommender, BPRRecommender, history_of
import matplotlib
matplotlib.use("Agg")
from plot import plot_metric_by_param

FACTORS = (8, 16, 32, 64, 128)
SEEDS = (0, 1, 2, 3, 4)
ratings, movies = load()
rows, times = [], []


def frame(res, name, f, seed, part, proto):
    return pd.DataFrame({"model": name, "factors": f, "seed": seed, "part": part, "user": res["users"],
                         "recall": res["recalls"], "ndcg": res["ndcgs"], "protocol": proto})


def run_split(train, test, part, proto):
    pop = popularity_ranking(train)
    rows.append(frame(evaluate(make_recommender(pop), train, test), "popularity", 0, 0, part, proto))
    inter, hist = Interactions(train, "thích"), history_of(train)
    for f in FACTORS:
        for s in SEEDS:
            for name, cls in (("ALS", ALSRecommender), ("BPR", BPRRecommender)):
                t0 = time.perf_counter()
                rec = cls(inter, hist, factors=f, seed=s, fallback=pop) if name == "ALS" else \
                    cls(inter, factors=f, seed=s, fallback=pop)
                times.append({"model": name, "factors": f, "s": time.perf_counter() - t0, "nnz": inter.X.nnz})
                rows.append(frame(evaluate(rec, train, test), name, f, s, part, proto))


t_start = time.perf_counter()
tr, te = time_split(ratings)
run_split(tr, te, "", "(a) time_split")
for lab, a, b in rolling_windows(ratings):
    run_split(a, b, lab, "(b) gộp 7 mốc")

# (c) từng user, chỉ ALS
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
seen9 = tr9.groupby("userId").movieId.apply(set).to_dict()
hist9 = history_of(tr9)
eval_users = sorted(set(te9[te9.rating >= POSITIVE].userId) & set(seen9))
lists = {}
for s_, us in pd.Series(eval_users, index=snap.loc[eval_users].to_numpy()).groupby(level=0):
    inter = Interactions(r_sorted.iloc[: np.searchsorted(rt, s_, side="left")], "thích")
    for f in FACTORS:
        for s in SEEDS:
            t0 = time.perf_counter()
            rec = ALSRecommender(inter, hist9, factors=f, seed=s, fallback=asof_pop)
            times.append({"model": "ALS", "factors": f, "s": time.perf_counter() - t0, "nnz": inter.X.nnz})
            for u in us:
                lists[(f, s, u)] = rec(u, seen9[u], 10)
pop_c = lambda u, seen, k: [m for m in asof_pop(u) if m not in seen][:k]
rows.append(frame(evaluate(pop_c, tr9, te9), "popularity", 0, 0, "", "(c) từng user"))
als_c = {(f, s): (lambda f_, s_: (lambda u, seen, k: lists[(f_, s_, u)][:k]))(f, s) for f in FACTORS for s in SEEDS}
for (f, s), fn in als_c.items():
    rows.append(frame(evaluate(fn, tr9, te9), "ALS", f, s, "", "(c) từng user"))
print(f"E19 chạy xong trong {time.perf_counter() - t_start:.0f} s")

df = pd.concat(rows, ignore_index=True)
tm = pd.DataFrame(times)
print("\nE19 thời gian huấn luyện TB (s) trên toàn bộ các lần chạy:")
print(tm.groupby(["model", "factors"]).s.agg(["mean", "count"]).round(3).unstack(0).to_string())

summary = {}
for proto in df.protocol.unique():
    d0 = df[df.protocol == proto]
    pop = d0[d0.model == "popularity"].set_index(["part", "user"]).recall
    print(f"\n-- {proto}: {len(pop)} lượt chấm; Recall@10 TB ± độ lệch chuẩn qua 5 seed; [CI 95% bootstrap theo"
          f" user trên Recall TB 5 seed]; chênh so với popularity ({pop.mean():.4f}) và so với 32 factors")
    for name in ("ALS", "BPR"):
        dm = d0[d0.model == name]
        if dm.empty:
            continue
        avg = dm.groupby(["factors", "part", "user"])[["recall", "ndcg"]].mean().reset_index()
        ref32 = avg[avg.factors == 32].set_index(["part", "user"]).recall
        for f in FACTORS:
            seeds = dm[dm.factors == f].groupby("seed")[["recall", "ndcg"]].mean()
            a = avg[avg.factors == f]
            m, lo, hi = cluster_bootstrap(a.rename(columns={"recall": "value"}))
            ar = a.set_index(["part", "user"]).recall
            pm, plo, phi = cluster_bootstrap((ar - pop).rename("value").reset_index())
            qm, qlo, qhi = cluster_bootstrap((ar - ref32).rename("value").reset_index())
            summary[(proto, name, f)] = dict(recall=seeds.recall.mean(), recall_sd=seeds.recall.std(ddof=1),
                                             ndcg=seeds.ndcg.mean(), lo=lo, hi=hi)
            print(f"   {name} f={f:3d}: recall {seeds.recall.mean():.4f} ± {seeds.recall.std(ddof=1):.4f}"
                  f" [{lo:.4f}, {hi:.4f}]  ndcg {seeds.ndcg.mean():.4f} ± {seeds.ndcg.std(ddof=1):.4f}"
                  f" | − pop {pm:+.4f} [{plo:+.4f}, {phi:+.4f}]"
                  + ("" if f == 32 else f" | − f32 {qm:+.4f} [{qlo:+.4f}, {qhi:+.4f}]"))
    if not d0[d0.model == "BPR"].empty:
        a = d0[d0.model != "popularity"].groupby(["model", "factors", "part", "user"]).recall.mean()
        best_als = max(FACTORS, key=lambda f: summary[(proto, "ALS", f)]["recall"])
        best_bpr = max(FACTORS, key=lambda f: summary[(proto, "BPR", f)]["recall"])
        diff = (a.loc["BPR", best_bpr] - a.loc["ALS", best_als]).rename("value").reset_index()
        m, lo, hi = cluster_bootstrap(diff)
        print(f"   BPR tốt nhất (f={best_bpr}) − ALS tốt nhất (f={best_als}): {m:+.4f} [{lo:+.4f}, {hi:+.4f}]")

# ---------- Nhóm lịch sử theo factors ((c), P = 5, TB 5 seed) ----------
print("\nE19 theo nhóm độ dài lịch sử, (c), cố định P = 5, ALS TB 5 seed (Recall@10 [CI 95%])")
hist_len = tr9.groupby("userId").size()
grp = {}
fpop = evaluate_fixed_relevant(pop_c, tr9, te9, n_rel=5)
for f in (0,) + FACTORS:
    if f == 0:
        g = fpop
    else:
        parts = [evaluate_fixed_relevant(als_c[(f, s)], tr9, te9, n_rel=5) for s in SEEDS]
        g = pd.concat(parts).groupby("user")[["recall", "ndcg"]].mean().reset_index()
    g["group"] = pd.cut(hist_len.loc[g.user].to_numpy(), HIST_BINS, labels=HIST_LABELS, right=False)
    cells = []
    for lab in HIST_LABELS:
        m, lo, hi = cluster_bootstrap(g[g.group == lab].rename(columns={"recall": "value"}))
        grp[(f, lab)] = (m, lo, hi)
        cells.append(f"{lab}: {m:.4f} [{lo:.4f}, {hi:.4f}]")
    print(f"   {'popularity' if f == 0 else f'ALS f={f}':12s} " + " | ".join(cells))

# ---------- Hình ----------
proto = "(c) từng user"
res = {f: {"recall@k": summary[(proto, "ALS", f)]["recall"], "ndcg@k": summary[(proto, "ALS", f)]["ndcg"]}
       for f in FACTORS}
popc = df[(df.protocol == proto) & (df.model == "popularity")]
plot_metric_by_param(res, "số factors (ALS 'thích', TB 5 seed)",
                     baseline={"popularity": {"recall@k": popc.recall.mean(), "ndcg@k": popc.ndcg.mean()}},
                     title="E19: ALS theo số factors, (c) từng user", filename="e19_factors.png")
plt.close("all")

fig, axes = plt.subplots(1, 3, figsize=(17, 4.4))
ax = axes[0]
for name, col in (("ALS", "C0"), ("BPR", "C3")):
    v = [summary[("(b) gộp 7 mốc", name, f)] for f in FACTORS]
    m = np.array([x["recall"] for x in v])
    ax.errorbar(FACTORS, m, yerr=[m - [x["lo"] for x in v], [x["hi"] for x in v] - m], fmt="o-", color=col,
                capsize=3, label=name, lw=2)
pb = df[(df.protocol == "(b) gộp 7 mốc") & (df.model == "popularity")].recall.mean()
ax.axhline(pb, color="0.4", ls="--", lw=1, label="popularity")
ax.set_xscale("log", base=2)
ax.set_xticks(FACTORS, [str(f) for f in FACTORS])
ax.set_xlabel("số factors")
ax.set_ylabel("Recall@10 (CI 95%)")
ax.set_title("(b) gộp 7 mốc: ALS so với BPR")
ax.legend(frameon=False)
ax = axes[1]
for lab, col in zip(HIST_LABELS, ("C1", "C2", "C4")):
    m = np.array([grp[(f, lab)][0] for f in FACTORS])
    ax.errorbar(FACTORS, m, yerr=[m - [grp[(f, lab)][1] for f in FACTORS], [grp[(f, lab)][2] for f in FACTORS] - m],
                fmt="o-", color=col, capsize=3, label=f"ALS, {lab}", lw=2)
    ax.axhline(grp[(0, lab)][0], color=col, ls=":", lw=1.5)
ax.set_xscale("log", base=2)
ax.set_xticks(FACTORS, [str(f) for f in FACTORS])
ax.set_xlabel("số factors")
ax.set_ylabel("Recall@10, P = 5 (CI 95%)")
ax.set_title("(c) theo nhóm lịch sử; chấm chấm = popularity cùng nhóm")
ax.legend(frameon=False, fontsize=8)
ax = axes[2]
for name, col in (("ALS", "C0"), ("BPR", "C3")):
    big = tm[tm.model == "BPR"].nnz.max()                    # ma trận lớn nhất mà cả hai cùng chạy (mốc 90%)
    t = tm[(tm.model == name) & (tm.nnz == big)].groupby("factors").s.mean()
    ax.plot(t.index, t.values, "o-", color=col, label=name, lw=2)
ax.set_xscale("log", base=2)
ax.set_xticks(FACTORS, [str(f) for f in FACTORS])
ax.set_xlabel("số factors")
ax.set_ylabel("giây mỗi lần huấn luyện")
ax.set_title("Thời gian huấn luyện, cùng ma trận (train mốc 90%)")
ax.legend(frameon=False)
for ax in axes:
    ax.spines[["top", "right"]].set_visible(False)
plt.tight_layout()
plt.savefig("Figure/e19_factors_detail.png", dpi=150)
plt.close(fig)
