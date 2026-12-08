"""E18 (Ngày 16): ALS (WMF [L3 tr.40 đến 41], thư viện `implicit`) 32 factors; so với popularity, content-based
và item-item.

Chạy: MPLBACKEND=Agg .venv/bin/python mvp2_als.py
Cấu hình chọn trước khi chạy: factors 32, λ = 0.1, 15 vòng; α = 40 (nhị phân) hoặc 8 (rating); 5 seed (0 đến 4)
vì ALS khởi tạo ngẫu nhiên: báo TB ± độ lệch chuẩn qua seed; CI bootstrap theo user trên Recall TB 5 seed.
Ba chế độ tương tác (mf.Interactions): "thích" (chế độ chính, E17), "mọi rating", "rating" (độ tin cậy).
Vector user tính bằng fold_in (công thức nghiệm [L3 tr.41]) từ lịch sử train của user, Y cố định.
Ba cách chấm như E12 đến E15: (a) time_split; (b) gộp 7 mốc; (c) từng user không rò rỉ: ALS huấn luyện trên mọi
rating trước đầu quý <= t_u (86 lần × 3 chế độ × 5 seed), user được fold-in từ train của họ.
So với: popularity, Bayes m = 100, khung 12 tháng, Rocchio chỉ thể loại (E12), item-item co ≥ 20, k = 30, tổng (E13).
"""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")       # `implicit` khuyên tắt luồng của OpenBLAS
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import (load, time_split, evaluate, per_user_time_split, rolling_windows, cluster_bootstrap,
                    evaluate_fixed_relevant, HIST_BINS, HIST_LABELS, POSITIVE)
from baselines import standard_systems, popularity_ranking, bayes_ranking, window_ranking
from content import ContentModel, make_rocchio
from item_cf import ItemSim, ItemKNN
from mf import Interactions, ALSRecommender, history_of, MODES

SEEDS = (0, 1, 2, 3, 4)
BASES = ["popularity", "bayes m=100", "khung 12 tháng"]
ROC, ITEM = "Rocchio chỉ thể loại", "item-item co≥20, k=30, tổng"
ALS = [f"ALS {m}" for m in MODES]
ratings, movies = load()
cm = ContentModel(movies, use_tags=False)
first_seen = ratings.groupby("movieId").timestamp.min()
cand_time = first_seen.reindex(cm.movie_ids).fillna(np.inf).to_numpy()


def frame(res, name, part, proto):
    return pd.DataFrame({"system": name, "part": part, "user": res["users"], "recall": res["recalls"],
                         "ndcg": res["ndcgs"], "protocol": proto})


rows, fit_times, fallbacks = [], [], {}


def run_split(train, test, part, proto):
    pop = popularity_ranking(train)
    hist = history_of(train)
    systems = {x: f for x, f in standard_systems(train).items() if x in BASES}
    systems[ROC] = make_rocchio(cm, train, candidate_mask=cand_time < test.timestamp.min(), fallback=pop)
    systems[ITEM] = ItemKNN(ItemSim(train), train, (20,), (30,), fallback=pop).make((20, 30, "tổng"))
    for mode in MODES:
        inter = Interactions(train, mode)
        for s in SEEDS:
            t0 = time.perf_counter()
            systems[f"ALS {mode} seed {s}"] = ALSRecommender(inter, hist, seed=s, fallback=pop)
            fit_times.append(time.perf_counter() - t0)
    for name, fn in systems.items():
        rows.append(frame(evaluate(fn, train, test), name, part, proto))
        if hasattr(fn, "n_fallback") and isinstance(fn, ALSRecommender):
            key = (proto, name.rsplit(" seed", 1)[0])
            fallbacks[key] = fallbacks.get(key, 0) + fn.n_fallback / len(SEEDS)


t_start = time.perf_counter()
tr, te = time_split(ratings)
run_split(tr, te, "", "(a) time_split")
for lab, a, b in rolling_windows(ratings):
    run_split(a, b, lab, "(b) gộp 7 mốc")

# ---------- (c) từng user, không rò rỉ ----------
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
hist9 = history_of(tr9)
eval_users = sorted(set(te9[te9.rating >= POSITIVE].userId) & set(seen9))
lists = {}                                                  # (tên, u) -> top-10
ik9 = ItemKNN(None, tr9, (20,), (30,), fallback=asof_pop)
fb_c = {}
for s_, us in pd.Series(eval_users, index=snap.loc[eval_users].to_numpy()).groupby(level=0):
    before = r_sorted.iloc[: np.searchsorted(rt, s_, side="left")]
    ik9.prefill(us.tolist(), seen9, 10, ItemSim(before))
    for mode in MODES:
        inter = Interactions(before, mode)
        for seed in SEEDS:
            t0 = time.perf_counter()
            rec = ALSRecommender(inter, hist9, seed=seed, fallback=asof_pop)
            fit_times.append(time.perf_counter() - t0)
            for u in us:
                lists[(f"ALS {mode} seed {seed}", u)] = rec(u, seen9[u], 10)
            fb_c[f"ALS {mode}"] = fb_c.get(f"ALS {mode}", 0) + rec.n_fallback / len(SEEDS)
for k, v in fb_c.items():
    fallbacks[("(c) từng user", k)] = v


def from_lists(name):
    return lambda u, seen, k: lists[(name, u)][:k]


systems_c = {"popularity": lambda u, seen, k: [m for m in asof_pop(u) if m not in seen][:k],
             "bayes m=100": asof_rec("bayes"), "khung 12 tháng": asof_rec("window"),
             ROC: make_rocchio(cm, tr9, candidate_mask=lambda u: cand_time < t_u[u], fallback=asof_pop),
             ITEM: ik9.make((20, 30, "tổng"))}
for mode in MODES:
    for seed in SEEDS:
        systems_c[f"ALS {mode} seed {seed}"] = from_lists(f"ALS {mode} seed {seed}")
for name, fn in systems_c.items():
    rows.append(frame(evaluate(fn, tr9, te9), name, "", "(c) từng user"))
print(f"E18 chạy xong trong {time.perf_counter() - t_start:.0f} s; {len(fit_times)} lần huấn luyện ALS,"
      f" mỗi lần TB {np.mean(fit_times):.2f} s (trung vị {np.median(fit_times):.2f} s)")

# ---------- Bảng ----------
df = pd.concat(rows, ignore_index=True)
is_als = df.system.str.startswith("ALS")
df["base"] = np.where(is_als, df.system.str.rsplit(" seed", n=1).str[0], df.system)
seed_tab = df[is_als].groupby(["protocol", "base", "system"])[["recall", "ndcg"]].mean().reset_index()
avg = df.groupby(["protocol", "base", "part", "user"])[["recall", "ndcg"]].mean().reset_index()
order = BASES + [ROC, ITEM] + ALS
summary = {}
print("\nE18 Recall@10 / NDCG@10; ALS: TB ± độ lệch chuẩn qua 5 seed; CI 95% bootstrap theo user"
      " (ALS: trên Recall TB 5 seed của mỗi user)")
for proto in df.protocol.unique():
    d0 = avg[avg.protocol == proto]
    print(f"\n-- {proto}: {d0[d0.base == 'popularity'].shape[0]} lượt chấm")
    base = d0[d0.base == "popularity"].set_index(["part", "user"]).recall
    item = d0[d0.base == ITEM].set_index(["part", "user"]).recall
    for name in order:
        d = d0[d0.base == name]
        m, lo, hi = cluster_bootstrap(d.rename(columns={"recall": "value"}))
        dr = d.set_index(["part", "user"]).recall
        dm, dlo, dhi = cluster_bootstrap((dr - base).rename("value").reset_index())
        im, ilo, ihi = cluster_bootstrap((dr - item).rename("value").reset_index())
        summary[(proto, name)] = (m, lo, hi)
        extra = ""
        if name.startswith("ALS"):
            st = seed_tab[(seed_tab.protocol == proto) & (seed_tab.base == name)]
            extra = (f" | 5 seed: recall {st.recall.mean():.4f} ± {st.recall.std(ddof=1):.4f},"
                     f" ndcg {st.ndcg.mean():.4f} ± {st.ndcg.std(ddof=1):.4f}"
                     f" | − item {im:+.4f} [{ilo:+.4f}, {ihi:+.4f}]")
            fb = fallbacks.get((proto, name))
            if fb:
                extra += f" | fallback TB {fb:.0f} lượt"
        print(f"   {name:28s} recall {m:.4f} [{lo:.4f}, {hi:.4f}]  ndcg {d.ndcg.mean():.4f}"
              + ("" if name == "popularity" else f" | − pop {dm:+.4f} [{dlo:+.4f}, {dhi:+.4f}]") + extra)

# ---------- Nhóm lịch sử và đặc điểm danh sách ((c), ALS seed 0) ----------
pick = ["popularity", "khung 12 tháng", ITEM, "ALS thích seed 0", "ALS mọi rating seed 0"]
print("\nE18 theo nhóm độ dài lịch sử, (c), cố định P = 5 (Recall@10 [CI 95%]); ALS dùng seed 0")
hist_len = tr9.groupby("userId").size()
for name in pick:
    f = evaluate_fixed_relevant(systems_c[name], tr9, te9, n_rel=5)
    f["group"] = pd.cut(hist_len.loc[f.user].to_numpy(), HIST_BINS, labels=HIST_LABELS, right=False)
    cells = []
    for lab in HIST_LABELS:
        m, lo, hi = cluster_bootstrap(f[f.group == lab].rename(columns={"recall": "value"}))
        cells.append(f"{lab}: {m:.4f} [{lo:.4f}, {hi:.4f}]")
    print(f"   {name:28s} " + " | ".join(cells))

print("\nE18 đặc điểm danh sách (c): độ phủ; số rating TB của phim được gợi ý; ILS thể loại (ngoài slides)")
cnt = ratings.movieId.value_counts()


def ils(lst):
    X = cm.X[[cm.index[m] for m in lst]]
    G = X @ X.T
    k = len(lst)
    return (G.sum() - np.trace(G)) / (k * (k - 1)) if k > 1 else np.nan


users9 = sorted(set(df[(df.protocol == "(c) từng user") & (df.system == "popularity")].user))
for name in pick:
    recs = [systems_c[name](u, seen9[u], 10) for u in users9]
    flat = [m for x in recs for m in x]
    print(f"   {name:28s} độ phủ {len(set(flat))}; số rating TB {cnt.reindex(flat).mean():.0f};"
          f" ILS {np.nanmean([ils(x) for x in recs]):.3f}")

# ---------- Hình ----------
fig, axes = plt.subplots(1, 3, figsize=(18, 4.6))
COL = {**{b: "0.55" for b in BASES}, ROC: "C1", ITEM: "C2", ALS[0]: "C0", ALS[1]: "C9", ALS[2]: "C4"}
for ax, proto in zip(axes, df.protocol.unique()):
    vals = [summary[(proto, n)] for n in order]
    m = np.array([v[0] for v in vals])
    err = np.array([[v[0] - v[1] for v in vals], [v[2] - v[0] for v in vals]])
    y = np.arange(len(order))[::-1]
    ax.barh(y, m, xerr=err, color=[COL[n] for n in order], capsize=2, height=0.7)
    ax.axvline(m[0], color="0.3", ls="--", lw=1)
    ax.set_yticks(y, order)
    ax.set_xlabel("Recall@10 (CI 95%); nét đứt = popularity")
    ax.set_title(proto)
    ax.spines[["top", "right"]].set_visible(False)
fig.suptitle("E18: ALS 32 factors (3 cách đổi rating thành tương tác ẩn, TB 5 seed) so với baseline, Rocchio, item-item")
plt.tight_layout()
plt.savefig("Figure/e18_als.png", dpi=150)
plt.close(fig)
