"""E12 (Ngày 12): hồ sơ user theo Rocchio [L4 tr.18], gợi ý top-10, so với baseline MVP 0.

Chạy: MPLBACKEND=Agg .venv/bin/python mvp1_rocchio.py

Hồ sơ Q_u = beta·mean(D+) − gamma·mean(D−), Q0 = 0. D+ = phim u chấm >= 4 trong train;
D− = phim u chấm <= 2. gamma = 0 là "trung bình vector phim đã thích" (nghiệm thu Ngày 12).
Nội dung: 4 biến thể của E11 (chỉ thể loại; + mọi tag; + 500 tag; + 100 tag); tag chỉ lấy trước mốc.
Ứng viên: chỉ phim đã có rating trước mốc (như baseline). Bộ lọc `not in seen` bật.
Ba cách chấm:
  (a) time_split (như MVP 0, 28 user);
  (b) gộp 7 mốc không chồng nhau (E8), tag và ứng viên theo từng mốc;
  (c) theo từng user không rò rỉ (E9 ii): ứng viên = phim có rating trước t_u; tag lấy theo ảnh chụp
      đầu quý <= t_u (bỏ tag tạo giữa đầu quý và t_u: thận trọng, không rò rỉ).
So với baselines.standard_systems (popularity, Bayes m = 100, khung 12 tháng). CI: bootstrap theo user.
"""
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import (load, time_split, evaluate, per_user_time_split, rolling_windows,
                    cluster_bootstrap, evaluate_fixed_relevant, HIST_BINS, HIST_LABELS, POSITIVE)
from baselines import standard_systems, popularity_ranking, make_recommender
from content import load_tags, ContentModel, make_rocchio

CONTENT = {"chỉ thể loại": dict(use_tags=False), "+ mọi tag": dict(),
           "+ 500 tag": dict(n_tags=500), "+ 100 tag": dict(n_tags=100)}
GAMMAS = [0.0, 0.25, 0.5]
BASES = ["popularity", "bayes m=100", "khung 12 tháng"]

ratings, movies = load()
tags = load_tags()
first_seen = ratings.groupby("movieId").timestamp.min()
cand_time = first_seen.reindex(movies.movieId).fillna(np.inf).to_numpy()   # theo thứ tự movies


def rocchio_systems(train, cutoff, mask, fallback):
    """12 hệ thống Rocchio (4 nội dung × 3 gamma) cho một cách chia có một mốc chung."""
    out = {}
    for cname, kw in CONTENT.items():
        model = ContentModel(movies, tags, tags_before=cutoff, **kw)
        for g in GAMMAS:
            out[f"{cname}, γ={g}"] = make_rocchio(model, train, gamma=g, candidate_mask=mask,
                                                  fallback=fallback)
    return out


def frame(res, name, part=""):
    return pd.DataFrame({"system": name, "part": part, "user": res["users"],
                         "recall": res["recalls"], "ndcg": res["ndcgs"]})


rows, fallbacks = [], {}
t_start = time.perf_counter()

# ---------- (a) time_split ----------
tr, te = time_split(ratings)
cut = te.timestamp.min()
mask = cand_time < cut
systems = {**{b: f for b, f in standard_systems(tr).items() if b in BASES},
           **rocchio_systems(tr, cut, mask, popularity_ranking(tr))}
for name, fn in systems.items():
    rows.append(frame(evaluate(fn, tr, te), name).assign(protocol="(a) time_split"))
    if hasattr(fn, "n_fallback"):
        fallbacks[("(a) time_split", name)] = fn.n_fallback

# ---------- (b) gộp 7 mốc ----------
for lab, a, b in rolling_windows(ratings):
    cut = b.timestamp.min()
    systems = {**{x: f for x, f in standard_systems(a).items() if x in BASES},
               **rocchio_systems(a, cut, cand_time < cut, popularity_ranking(a))}
    for name, fn in systems.items():
        rows.append(frame(evaluate(fn, a, b), name, lab).assign(protocol="(b) gộp 7 mốc"))
        if hasattr(fn, "n_fallback"):
            fallbacks[("(b) gộp 7 mốc", name)] = fallbacks.get(("(b) gộp 7 mốc", name), 0) + fn.n_fallback

# ---------- (c) theo từng user, không rò rỉ ----------
tr9, te9 = per_user_time_split(ratings)
t_u = te9.groupby("userId").timestamp.min()
# giây kể từ 1970 của đầu quý; không dùng astype("int64") vì pandas 3 lưu theo micro giây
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


models = {}   # (biến thể nội dung, ảnh chụp) -> ContentModel
for cname, kw in CONTENT.items():
    for s in snap.unique():
        models[(cname, s)] = ContentModel(movies, tags, tags_before=s, **kw)


def per_user_rocchio(cname, gamma):
    cache = {}

    def rec(u, seen, k):
        key = snap[u]
        if key not in cache:
            cache[key] = make_rocchio(models[(cname, key)], tr9, gamma=gamma,
                                      candidate_mask=lambda v: cand_time < t_u[v], fallback=asof_pop)
        return cache[key](u, seen, k)
    rec.caches = cache
    return rec


asof_bases = {"popularity": lambda u, seen, k: [m for m in asof_pop(u) if m not in seen][:k]}
# Bayes và khung 12 tháng theo thời điểm từng user (như E9 ii)
from baselines import bayes_ranking, window_ranking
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


asof_bases["bayes m=100"] = asof_rec("bayes")
asof_bases["khung 12 tháng"] = asof_rec("window")
systems = dict(asof_bases)
for cname in CONTENT:
    for g in GAMMAS:
        systems[f"{cname}, γ={g}"] = per_user_rocchio(cname, g)
results_c = {}
for name, fn in systems.items():
    results_c[name] = res = evaluate(fn, tr9, te9)
    rows.append(frame(res, name).assign(protocol="(c) từng user"))
    if hasattr(fn, "caches"):
        fallbacks[("(c) từng user", name)] = sum(f.n_fallback for f in fn.caches.values())

df = pd.concat(rows, ignore_index=True)
print(f"E12 chạy xong trong {time.perf_counter() - t_start:.0f} s;"
      f" ảnh chụp tag cho (c): {snap.nunique()} quý")
order = BASES + [f"{c}, γ={g}" for c in CONTENT for g in GAMMAS]

print("\nE12 Recall@10 / NDCG@10 trung bình [CI 95% của Recall, bootstrap theo user]")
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
        print(f"   {name:24s} recall {m:.4f} [{lo:.4f}, {hi:.4f}]  ndcg {nd:.4f}"
              + ("" if name == "popularity" else f" | − popularity {dm:+.4f} [{dlo:+.4f}, {dhi:+.4f}]")
              + (f" | fallback {fb}" if fb != "" else ""))

# ---------- Theo nhóm lịch sử, cố định P = 5 (như Q5b), cách chấm (c) ----------
print("\nE12 theo nhóm độ dài lịch sử, (c) từng user, cố định P = 5 phim thích (Recall@10 [CI 95%])")
pick = ["popularity", "khung 12 tháng", "chỉ thể loại, γ=0.0", "+ 500 tag, γ=0.0"]
hist = tr9.groupby("userId").size()
for name in pick:
    f = evaluate_fixed_relevant(systems[name], tr9, te9, n_rel=5)
    f["group"] = pd.cut(hist.loc[f.user].to_numpy(), HIST_BINS, labels=HIST_LABELS, right=False)
    cells = []
    for lab in HIST_LABELS:
        m, lo, hi = cluster_bootstrap(f[f.group == lab].rename(columns={"recall": "value"}))
        cells.append(f"{lab}: {m:.4f} [{lo:.4f}, {hi:.4f}]")
    print(f"   {name:22s} " + " | ".join(cells))

# ---------- Đa dạng / độ phổ biến của danh sách (c) ----------
print("\nE12 đặc điểm danh sách gợi ý, (c) từng user: số phim khác nhau được gợi ý (độ phủ),"
      " số rating TB của phim được gợi ý (độ phổ biến)")
cnt = ratings.movieId.value_counts()
seen9 = tr9.groupby("userId").movieId.apply(set).to_dict()
users9 = results_c["popularity"]["users"]
for name in pick:
    recs = [systems[name](u, seen9[u], 10) for u in users9]
    flat = [m for r in recs for m in r]
    print(f"   {name:22s} độ phủ {len(set(flat))} phim; số rating TB {cnt.reindex(flat).mean():.0f}")

# ---------- Hình ----------
fig, axes = plt.subplots(1, 3, figsize=(17, 4.6), sharey=False)
for ax, proto in zip(axes, df.protocol.unique()):
    vals = [summary[(proto, n)] for n in order]
    m = np.array([v[0] for v in vals])
    err = np.array([[v[0] - v[1] for v in vals], [v[2] - v[0] for v in vals]])
    colors = ["0.55"] * len(BASES) + [f"C{i // len(GAMMAS)}" for i in range(len(order) - len(BASES))]
    alphas = [1] * len(BASES) + [1.0, 0.65, 0.35] * len(CONTENT)
    y = np.arange(len(order))[::-1]
    for yi, mi, e0, e1, c, a in zip(y, m, err[0], err[1], colors, alphas):
        ax.barh(yi, mi, color=c, alpha=a, xerr=[[e0], [e1]], capsize=2, height=0.75)
    ax.axvline(m[0], color="0.3", linestyle="--", linewidth=1)
    ax.set_yticks(y, order if ax is axes[0] else [""] * len(order))
    ax.set_xlabel("Recall@10 (thanh lỗi: CI 95%)")
    ax.set_title(proto)
    ax.spines[["top", "right"]].set_visible(False)
fig.suptitle("E12: Rocchio (màu: biến thể nội dung; đậm → nhạt: γ = 0, 0.25, 0.5) so với baseline (xám);"
             " nét đứt = popularity")
plt.tight_layout()
plt.savefig("Figure/e12_rocchio.png", dpi=150)
plt.close(fig)
