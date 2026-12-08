"""E20 (Ngày 18): bớt dữ liệu train còn 25%, 50%, 75%, 100%; đường học; điểm bão hòa.

Chạy: MPLBACKEND=Agg .venv/bin/python mvp2_learning_curve.py
Cách bớt: mỗi seed s gán cho mọi rating một số ngẫu nhiên u ~ U(0, 1) (rng seed s); tỉ lệ f giữ rating có u < f.
  Các tập lồng nhau (25% ⊂ 50% ⊂ 75% ⊂ 100%), giống "hệ thống có ít dữ liệu hơn" một cách ngẫu nhiên.
  Mô hình (ALS, BPR, popularity) chỉ học từ phần giữ lại, kể cả lịch sử của user đích dùng để fold-in.
  Tập user được chấm và bộ lọc `seen` vẫn theo train đầy đủ, để mọi tỉ lệ chấm trên cùng user
  (nếu không, user mất hết rating sẽ bị evaluate() bỏ qua và mẫu số đổi theo tỉ lệ).
Hệ thống: ALS "thích" 32 factors (E19), BPR 64 factors (E19, chỉ (b)), popularity. Seed s dùng cho cả
  bớt dữ liệu và khởi tạo mô hình. Cách chấm: (b) gộp 7 mốc; (c) từng user không rò rỉ.
Độ thưa [L8 tr.27] của ma trận "thích" ở mỗi tỉ lệ, nối với vấn đề dữ liệu thưa [L2 tr.25 đến 26].
"""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import load, evaluate, per_user_time_split, rolling_windows, cluster_bootstrap, POSITIVE
from baselines import popularity_ranking
from mf import Interactions, ALSRecommender, BPRRecommender, history_of

FRACS = (0.25, 0.5, 0.75, 1.0)
SEEDS = (0, 1, 2, 3, 4)
ratings, movies = load()
keys = {s: pd.Series(np.random.default_rng(s).random(len(ratings)), index=ratings.index) for s in SEEDS}


def keep(df, f, s):
    return df[keys[s].loc[df.index] < f] if f < 1 else df


def with_seen(rec, full_seen):
    """evaluate() truyền seen theo train đầy đủ; rec chỉ biết phần giữ lại, nên dùng seen đầy đủ để lọc."""
    return lambda u, seen, k: rec(u, full_seen.get(u, seen), k)


def pop_rec(train_sub, fb_fn=None):
    rank = train_sub[train_sub.rating >= POSITIVE].movieId.value_counts().index.tolist()
    return lambda u, seen, k: [m for m in rank if m not in seen][:k]


rows, sparsity = [], []
t_start = time.perf_counter()

# độ thưa của ma trận "thích" trên toàn bộ dữ liệu ở mỗi tỉ lệ
for f in FRACS:
    for s in SEEDS:
        it = Interactions(keep(ratings, f, s), "thích")
        sparsity.append({"frac": f, "seed": s, "users": it.shape[0], "items": it.shape[1], "nnz": it.X.nnz,
                         "sparsity": it.sparsity, "sparsity_full_grid": 1 - it.X.nnz / (610 * 9724)})

# ---------- (b) gộp 7 mốc ----------
for lab, a, b in rolling_windows(ratings):
    full_seen = a.groupby("userId").movieId.apply(set).to_dict()
    for f in FRACS:
        for s in SEEDS:
            sub = keep(a, f, s)
            inter, hist = Interactions(sub, "thích"), history_of(sub)
            pop = popularity_ranking(sub)
            systems = {"popularity": pop_rec(sub),
                       "ALS 32": ALSRecommender(inter, hist, factors=32, seed=s, fallback=pop),
                       "BPR 64": BPRRecommender(inter, factors=64, seed=s, fallback=pop)}
            for name, rec in systems.items():
                res = evaluate(with_seen(rec, full_seen), a, b)
                rows.append(pd.DataFrame({"protocol": "(b) gộp 7 mốc", "system": name, "frac": f, "seed": s,
                                          "part": lab, "user": res["users"], "recall": res["recalls"],
                                          "ndcg": res["ndcgs"]}))

# ---------- (c) từng user, không rò rỉ ----------
tr9, te9 = per_user_time_split(ratings)
t_u = te9.groupby("userId").timestamp.min()
snap = (pd.to_datetime(t_u, unit="s").dt.to_period("Q").dt.start_time - pd.Timestamp(0)) // pd.Timedelta(seconds=1)
assert (snap <= t_u).all() and (snap > t_u - 92 * 86400).all()
seen9 = tr9.groupby("userId").movieId.apply(set).to_dict()
eval_users = sorted(set(te9[te9.rating >= POSITIVE].userId) & set(seen9))
groups = pd.Series(eval_users, index=snap.loc[eval_users].to_numpy()).groupby(level=0)
for f in FRACS:
    for s in SEEDS:
        sub_all = keep(ratings, f, s)
        likes = sub_all[sub_all.rating >= POSITIVE].sort_values("timestamp", kind="stable")
        lt = likes.timestamp.to_numpy()
        r_sorted = sub_all.sort_values("timestamp", kind="stable")
        rt = r_sorted.timestamp.to_numpy()
        hist = history_of(keep(tr9, f, s))
        pop_cache = {}

        def asof_pop(u):
            t = t_u[u]
            if t not in pop_cache:
                pop_cache[t] = likes.iloc[: np.searchsorted(lt, t, side="left")].movieId.value_counts().index.tolist()
            return pop_cache[t]

        lists = {}
        for s_, us in groups:
            inter = Interactions(r_sorted.iloc[: np.searchsorted(rt, s_, side="left")], "thích")
            rec = ALSRecommender(inter, hist, factors=32, seed=s, fallback=asof_pop)
            for u in us:
                lists[u] = rec(u, seen9[u], 10)
        systems = {"popularity": lambda u, seen, k: [m for m in asof_pop(u) if m not in seen][:k],
                   "ALS 32": lambda u, seen, k: lists[u][:k]}
        for name, rec in systems.items():
            res = evaluate(rec, tr9, te9)
            rows.append(pd.DataFrame({"protocol": "(c) từng user", "system": name, "frac": f, "seed": s,
                                      "part": "", "user": res["users"], "recall": res["recalls"],
                                      "ndcg": res["ndcgs"]}))
print(f"E20 chạy xong trong {time.perf_counter() - t_start:.0f} s")

sp_ = pd.DataFrame(sparsity).groupby("frac")[["nnz", "items", "sparsity", "sparsity_full_grid"]].mean()
print("\nE20 ma trận 'thích' trên toàn bộ dữ liệu theo tỉ lệ giữ lại (TB 5 seed): số ô, số phim còn lại,"
      " độ thưa trên lưới phim còn lại, độ thưa trên lưới đầy đủ 610 × 9724")
print(sp_.to_string(float_format=lambda x: f"{x:.4f}" if x < 1 else f"{x:.0f}"))

df = pd.concat(rows, ignore_index=True)
summary = {}
for proto in df.protocol.unique():
    d0 = df[df.protocol == proto]
    print(f"\n-- {proto}: Recall@10 TB ± độ lệch chuẩn qua 5 seed [CI 95% bootstrap theo user trên TB 5 seed];"
          f" bước tăng so với tỉ lệ liền trước [CI 95%]")
    for name in d0.system.unique():
        d = d0[d0.system == name]
        avg = d.groupby(["frac", "part", "user"])[["recall", "ndcg"]].mean().reset_index()
        prev = None
        for f in FRACS:
            seeds = d[d.frac == f].groupby("seed")[["recall", "ndcg"]].mean()
            a = avg[avg.frac == f]
            m, lo, hi = cluster_bootstrap(a.rename(columns={"recall": "value"}))
            summary[(proto, name, f)] = (seeds.recall.mean(), seeds.recall.std(ddof=1), lo, hi, seeds.ndcg.mean())
            step = ""
            if prev is not None:
                dd = (a.set_index(["part", "user"]).recall - prev).rename("value").reset_index()
                sm, slo, shi = cluster_bootstrap(dd)
                step = f" | so với {FRACS[FRACS.index(f) - 1]:.0%}: {sm:+.4f} [{slo:+.4f}, {shi:+.4f}]"
            prev = a.set_index(["part", "user"]).recall
            print(f"   {name:10s} {f:4.0%}: recall {seeds.recall.mean():.4f} ± {seeds.recall.std(ddof=1):.4f}"
                  f" [{lo:.4f}, {hi:.4f}]  ndcg {seeds.ndcg.mean():.4f}{step}")
    if "ALS 32" in d0.system.unique():
        avg = d0.groupby(["system", "frac", "part", "user"]).recall.mean()
        for f in FRACS:
            dd = (avg.loc["ALS 32", f] - avg.loc["popularity", f]).rename("value").reset_index()
            m, lo, hi = cluster_bootstrap(dd)
            print(f"   ALS 32 − popularity ở {f:.0%}: {m:+.4f} [{lo:+.4f}, {hi:+.4f}]")

# ---------- Hình ----------
fig, axes = plt.subplots(1, 3, figsize=(17, 4.4))
COL = {"popularity": "0.45", "ALS 32": "C0", "BPR 64": "C3"}
xs = [int(f * 100) for f in FRACS]
for ax, proto in zip(axes[:2], ["(b) gộp 7 mốc", "(c) từng user"]):
    for name in [n for n in COL if (proto, n, 1.0) in summary]:
        v = [summary[(proto, name, f)] for f in FRACS]
        m = np.array([x[0] for x in v])
        ax.errorbar(xs, m, yerr=[m - [x[2] for x in v], [x[3] for x in v] - m], fmt="o-", color=COL[name],
                    capsize=3, lw=2, label=name)
    ax.set_xticks(xs, [f"{x}%" for x in xs])
    ax.set_xlabel("tỉ lệ rating train giữ lại")
    ax.set_ylabel("Recall@10 (CI 95%, TB 5 seed)")
    ax.set_title(proto)
    ax.legend(frameon=False)
ax = axes[2]
ax.plot(xs, sp_.sparsity_full_grid.to_numpy() * 100, "o-", color="C2", lw=2)
ax.set_xticks(xs, [f"{x}%" for x in xs])
ax.set_xlabel("tỉ lệ rating train giữ lại")
ax.set_ylabel("độ thưa ma trận 'thích' (%), lưới 610 × 9724")
ax.set_title("Độ thưa [L8 tr.27] theo tỉ lệ giữ lại")
for ax in axes:
    ax.spines[["top", "right"]].set_visible(False)
fig.suptitle("E20: đường học khi bớt dữ liệu train")
plt.tight_layout()
plt.savefig("Figure/e20_learning_curve.png", dpi=150)
plt.close(fig)
