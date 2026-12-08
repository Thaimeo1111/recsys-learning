"""E15 (Ngày 14): user-user với Pearson [L2 tr.14 đến 19]; thời gian chạy user-user so với item-item.

Chạy: MPLBACKEND=Agg .venv/bin/python mvp1_useruser.py
1. Ví dụ Alice [L2 tr.15]: tái tạo sim và pred(Alice, Item5) [L2 tr.17]; kiểm Pearson với vòng lặp pandas.
2. Chấm top-10, ba cách như E12, E13. Lưới: Pearson thuần / significance weighting min(|P|,50)/50
   [L2 tr.19] × k ∈ {20, 50} láng giềng × {pred [L2 tr.17], tổng (ngoài slides)}.
   So với baseline và item-item tốt nhất của E13 (co ≥ 20, k = 30, tổng).
   (c) từng user không rò rỉ: láng giềng chỉ dùng rating trước đầu quý <= t_u; hồ sơ user đích = train của họ.
3. Thời gian: tiền xử lý và gợi ý top-10 cho mọi user, trên toàn bộ dữ liệu và khi lấy 25% đến 100% user.
4. Theo nhóm lịch sử (P = 5), độ phủ, độ phổ biến, ILS thể loại.
"""
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import (load, time_split, evaluate, per_user_time_split, rolling_windows,
                    cluster_bootstrap, evaluate_fixed_relevant, HIST_BINS, HIST_LABELS, POSITIVE)
from baselines import standard_systems, popularity_ranking, bayes_ranking, window_ranking
from content import ContentModel
from item_cf import ItemSim, ItemKNN, item_knn_scores, top_k_from_scores
from user_cf import UserData, UserKNN, pearson_bruteforce, user_knn_scores

ratings, movies = load()

# ---------- 1. Ví dụ Alice [L2 tr.15, tr.17] ----------
M = {0: [5, 3, 4, 4, None], 1: [3, 1, 2, 3, 3], 2: [4, 3, 4, 3, 5], 3: [3, 3, 1, 5, 4], 4: [1, 5, 5, 2, 1]}
toy = pd.DataFrame([(u, i + 1, float(v)) for u, vs in M.items() for i, v in enumerate(vs) if v is not None],
                   columns=["userId", "movieId", "rating"])
d = UserData(toy[toy.userId > 0])
alice = toy[toy.userId == 0]
r, b = d.target_vectors(alice.movieId, alice.rating)
sim, n = d.pearson(r, b)
assert np.allclose(sim, [0.8528, 0.7071, 0.0, -0.7921], atol=1e-4)
assert np.allclose(sim, [pearson_bruteforce(toy, 0, x) for x in range(1, 5)], atol=1e-6)
pred5 = user_knn_scores(d, sim, alice.rating.mean(), (2,))[2][0][d.index[5]]
assert abs(pred5 - (4 + (0.8528 * (3 - 2.4) + 0.7071 * (5 - 3.8)) / (0.8528 + 0.7071))) < 1e-3
print(f"E15 ví dụ Alice: sim = {', '.join(f'{x:.2f}' for x in sim)} (User1..User4); pred(Alice, Item5) với 2 láng giềng"
      f" = {pred5:.2f}. Slide tr.15 ghi User2 = 0.00, User3 = 0.70: hai số bị đổi chỗ")

tr, te = time_split(ratings)
D = UserData(tr)
rng = np.random.default_rng(0)
err = 0.0
for a, b_ in rng.choice(tr.userId.unique(), (20, 2)):
    if a == b_:
        continue
    g = tr[tr.userId == a]
    s, _ = D.pearson(*D.target_vectors(g.movieId, g.rating))
    err = max(err, abs(s[np.searchsorted(D.users, b_)] - pearson_bruteforce(tr, a, b_)))
print(f"E15 20 cặp user thật: sai lệch lớn nhất so với vòng lặp {err:.1e}")

# ---------- 2. Chấm điểm ----------
SIGS, KS = (0, 50), (20, 50)
BASES = ["popularity", "bayes m=100", "khung 12 tháng"]
ITEM = "item-item co≥20, k=30, tổng"


def vname(v):
    s, k, kind = v
    return f"{'Pearson' if s == 0 else 'Pearson+sig50'}, k={k}, {kind}"


def frame(res, name, part=""):
    return pd.DataFrame({"system": name, "part": part, "user": res["users"],
                         "recall": res["recalls"], "ndcg": res["ndcgs"]})


rows, fallbacks = [], {}
t_start = time.perf_counter()


def run_split(train, test, part, proto):
    fb = popularity_ranking(train)
    uk = UserKNN(UserData(train), train, SIGS, KS, fallback=fb)
    ik = ItemKNN(ItemSim(train), train, (20,), (30,), fallback=fb)
    systems = {x: f for x, f in standard_systems(train).items() if x in BASES}
    systems.update({vname(v): uk.make(v) for v in uk.variants()})
    systems[ITEM] = ik.make((20, 30, "tổng"))
    for name, fn in systems.items():
        rows.append(frame(evaluate(fn, train, test), name, part).assign(protocol=proto))
    for v, c in uk.n_fallback.items():
        fallbacks[(proto, vname(v))] = fallbacks.get((proto, vname(v)), 0) + c
    return uk.variants()


VARIANTS = run_split(tr, te, "", "(a) time_split")
for lab, a, b_ in rolling_windows(ratings):
    run_split(a, b_, lab, "(b) gộp 7 mốc")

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
uk9 = UserKNN(None, tr9, SIGS, KS, fallback=asof_pop)
ik9 = ItemKNN(None, tr9, (20,), (30,), fallback=asof_pop)
for s, us in pd.Series(eval_users, index=snap.loc[eval_users].to_numpy()).groupby(level=0):
    before = r_sorted.iloc[: np.searchsorted(rt, s, side="left")]
    uk9.prefill(us.tolist(), seen9, 10, UserData(before))
    ik9.prefill(us.tolist(), seen9, 10, ItemSim(before))
systems_c = {"popularity": lambda u, seen, k: [m for m in asof_pop(u) if m not in seen][:k],
             "bayes m=100": asof_rec("bayes"), "khung 12 tháng": asof_rec("window")}
systems_c.update({vname(v): uk9.make(v) for v in VARIANTS})
systems_c[ITEM] = ik9.make((20, 30, "tổng"))
results_c = {}
for name, fn in systems_c.items():
    results_c[name] = res = evaluate(fn, tr9, te9)
    rows.append(frame(res, name).assign(protocol="(c) từng user"))
for v, c in uk9.n_fallback.items():
    fallbacks[("(c) từng user", vname(v))] = c

df = pd.concat(rows, ignore_index=True)
print(f"\nE15 chấm xong trong {time.perf_counter() - t_start:.0f} s")
order = BASES + [vname(v) for v in VARIANTS] + [ITEM]
print("\nE15 Recall@10 / NDCG@10 [CI 95% của Recall, bootstrap theo user]; chênh so với popularity;"
      " fallback = số lượt user có < 10 phim có điểm")
summary = {}
for proto in df.protocol.unique():
    d0 = df[df.protocol == proto]
    print(f"\n-- {proto}: {d0[d0.system == 'popularity'].shape[0]} lượt chấm")
    base = d0[d0.system == "popularity"].set_index(["part", "user"]).recall
    item = d0[d0.system == ITEM].set_index(["part", "user"]).recall
    for name in order:
        d = d0[d0.system == name]
        m, lo, hi = cluster_bootstrap(d.rename(columns={"recall": "value"}))
        dr = d.set_index(["part", "user"]).recall
        dm, dlo, dhi = cluster_bootstrap((dr - base).rename("value").reset_index())
        im, ilo, ihi = cluster_bootstrap((dr - item).rename("value").reset_index())
        summary[(proto, name)] = (m, lo, hi)
        fb = fallbacks.get((proto, name), "")
        print(f"   {name:30s} recall {m:.4f} [{lo:.4f}, {hi:.4f}]  ndcg {d.ndcg.mean():.4f}"
              + ("" if name == "popularity" else f" | − pop {dm:+.4f} [{dlo:+.4f}, {dhi:+.4f}]")
              + ("" if name in BASES or name == ITEM else f" | − item {im:+.4f} [{ilo:+.4f}, {ihi:+.4f}]")
              + (f" | fallback {fb}" if fb != "" else ""))

# ---------- 3. Thời gian chạy ----------
print("\nE15 thời gian (toàn bộ dữ liệu, numpy dạng dày, máy 8 nhân; trung vị 3 lần):"
      " tiền xử lý + gợi ý top-10 cho mọi user")
UU, II = (50, 50, "tổng"), (20, 30)


def bench(data_ratings):
    users = np.sort(data_ratings.userId.unique())
    hist = {u: g for u, g in data_ratings.groupby("userId")}
    out = {}
    # item-item: tính trước ma trận sim [L2 tr.23], lúc gợi ý chỉ tra láng giềng
    t0 = time.perf_counter()
    S = ItemSim(data_ratings)
    t1 = time.perf_counter()
    for u in users:
        g = hist[u]
        idx = np.array([S.index[m] for m in g.movieId])
        _, total = item_knn_scores(S, idx, g.rating.to_numpy(np.float32), II[0], (II[1],))[II[1]]
        top_k_from_scores(np.where(total > 0, total, np.nan), total, ~np.isin(S.movie_ids, g.movieId),
                          S.movie_ids, 10)
    t2 = time.perf_counter()
    out["item-item"] = (t1 - t0, t2 - t1)
    # user-user: ma trận rating, tính Pearson của user đích với mọi user lúc gợi ý
    t0 = time.perf_counter()
    Dd = UserData(data_ratings)
    t1 = time.perf_counter()
    for u in users:
        g = hist[u]
        s, n = Dd.pearson(*Dd.target_vectors(g.movieId, g.rating))
        s[Dd.users == u] = 0
        s = s * np.minimum(n, 50) / 50
        _, total = user_knn_scores(Dd, s, g.rating.mean(), (UU[1],))[UU[1]]
        top_k_from_scores(np.where(total > 0, total, np.nan), total, ~np.isin(Dd.movie_ids, g.movieId),
                          Dd.movie_ids, 10)
    t2 = time.perf_counter()
    out["user-user"] = (t1 - t0, t2 - t1)
    return out


def med(f, reps=3):
    res = [f() for _ in range(reps)]
    return {k: tuple(np.median([r[k][i] for r in res]) for i in range(2)) for k in res[0]}


full = med(lambda: bench(ratings))
for k, (pre, q) in full.items():
    print(f"   {k:9s}: tiền xử lý {pre:.2f} s; gợi ý cho {ratings.userId.nunique()} user {q:.1f} s"
          f" ({q / ratings.userId.nunique() * 1000:.0f} ms/user); tổng {pre + q:.1f} s")
scale = []
all_users = np.sort(ratings.userId.unique())
for frac in (0.25, 0.5, 0.75, 1.0):
    us = np.random.default_rng(42).choice(all_users, int(round(frac * len(all_users))), replace=False)
    sub = ratings[ratings.userId.isin(us)]
    res = full if frac == 1.0 else med(lambda: bench(sub))
    for k, (pre, q) in res.items():
        scale.append({"frac": frac, "n_users": len(us), "n_items": sub.movieId.nunique(), "system": k,
                      "pre": pre, "query_per_user_ms": q / len(us) * 1000, "total": pre + q})
scale = pd.DataFrame(scale)
print("   theo số user (lấy ngẫu nhiên, seed 42):")
print(scale.to_string(index=False, float_format=lambda x: f"{x:.2f}"))

# ---------- 4. Nhóm, độ phủ, đa dạng ((c)) ----------
pick = ["popularity", "khung 12 tháng", vname((50, 50, "tổng")), vname((0, 50, "tổng")), ITEM]
print("\nE15 theo nhóm độ dài lịch sử, (c), cố định P = 5 (Recall@10 [CI 95%])")
hist_len = tr9.groupby("userId").size()
for name in pick:
    f = evaluate_fixed_relevant(systems_c[name], tr9, te9, n_rel=5)
    f["group"] = pd.cut(hist_len.loc[f.user].to_numpy(), HIST_BINS, labels=HIST_LABELS, right=False)
    cells = []
    for lab in HIST_LABELS:
        m, lo, hi = cluster_bootstrap(f[f.group == lab].rename(columns={"recall": "value"}))
        cells.append(f"{lab}: {m:.4f} [{lo:.4f}, {hi:.4f}]")
    print(f"   {name:30s} " + " | ".join(cells))

print("\nE15 đặc điểm danh sách (c): độ phủ; số rating TB của phim được gợi ý; ILS thể loại (ngoài slides)")
cm = ContentModel(movies, use_tags=False)
cnt = ratings.movieId.value_counts()
users9 = results_c["popularity"]["users"]


def ils(lst):
    X = cm.X[[cm.index[m] for m in lst]]
    G = X @ X.T
    k = len(lst)
    return (G.sum() - np.trace(G)) / (k * (k - 1)) if k > 1 else np.nan


for name in pick:
    recs = [systems_c[name](u, seen9[u], 10) for u in users9]
    flat = [m for x in recs for m in x]
    print(f"   {name:30s} độ phủ {len(set(flat))}; số rating TB {cnt.reindex(flat).mean():.0f};"
          f" ILS {np.nanmean([ils(x) for x in recs]):.3f}")

# ---------- Hình ----------
fig, axes = plt.subplots(1, 3, figsize=(17, 5), gridspec_kw={"width_ratios": [1.5, 1, 1]})
ax = axes[0]
proto = "(c) từng user"
vals = [summary[(proto, n)] for n in order]
m = np.array([v[0] for v in vals])
err = np.array([[v[0] - v[1] for v in vals], [v[2] - v[0] for v in vals]])
colors = ["0.55"] * len(BASES) + [("C0" if v[0] == 0 else "C1") for v in VARIANTS] + ["C2"]
alphas = [1] * len(BASES) + [1.0 if v[2] == "pred" else 0.5 for v in VARIANTS] + [0.5]
y = np.arange(len(order))[::-1]
for yi, mi, e0, e1, c, a in zip(y, m, err[0], err[1], colors, alphas):
    ax.barh(yi, mi, color=c, alpha=a, xerr=[[e0], [e1]], capsize=2, height=0.75)
ax.axvline(m[0], color="0.3", ls="--", lw=1)
ax.set_yticks(y, order)
ax.set_xlabel("Recall@10, (c) từng user (CI 95%); nét đứt = popularity")
ax.set_title("Đậm = pred [L2 tr.17], nhạt = tổng (ngoài slides)")
for ax, col, lab in [(axes[1], "pre", "tiền xử lý (s)"), (axes[2], "query_per_user_ms", "gợi ý, ms mỗi user")]:
    for i, (k, g) in enumerate(scale.groupby("system")):
        ax.plot(g.n_users, g[col], "o-", color=f"C{2 if k == 'item-item' else 1}", label=k, lw=2, ms=6)
    ax.set_xlabel("số user (lấy ngẫu nhiên)")
    ax.set_ylabel(lab)
    ax.set_xticks(sorted(scale.n_users.unique()))
    ax.legend(frameon=False)
    ax.set_title(f"Thời gian: {lab}")
for ax in axes:
    ax.spines[["top", "right"]].set_visible(False)
fig.suptitle("E15: user-user (Pearson) so với item-item và baseline; thời gian chạy")
plt.tight_layout()
plt.savefig("Figure/e15_useruser.png", dpi=150)
plt.close(fig)
