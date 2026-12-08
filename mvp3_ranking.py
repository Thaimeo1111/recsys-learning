"""E23 (Ngày 21): tầng ranking xếp lại 200 ứng viên bằng lai trọng số [L7 tr.11 đến 13]; lai chuyển dịch cho
user mới [L7 tr.14]; thời gian chấm toàn bộ phim so với chỉ chấm ứng viên; kết luận MVP 3.

Chạy: MPLBACKEND=Agg .venv/bin/python mvp3_ranking.py
Trọng số β "khởi tạo theo kinh nghiệm" [L7 tr.12]: thử mọi β trên lưới bước 0.1 của 5 thành phần (Σβ = 1,
1001 bộ) trên dữ liệu lịch sử = 4 mốc đầu của (b) (30% đến 60%), chọn bộ có Recall@10 TB 5 seed cao nhất; rồi
chấm trên 3 mốc sau của (b) (70% đến 90%) và cách (c) (từng user, không rò rỉ). β chỉ là 5 con số chọn trên
dữ liệu cũ hơn; mốc chấm (b) không trùng mốc chọn; (c) trùng thời gian với các mốc chọn (ghi rõ khi kết luận).
Hệ thống so sánh (đều chấm bằng common.evaluate): Bayes m = 100, ALS (top-10 thẳng), thứ tự ứng viên của retrieval,
từng thành phần một mình (xếp lại ứng viên), lai trọng số đều (0.2 mỗi thành phần), lai trọng số đã chọn,
lai trọng số đã chọn nhưng chấm mọi phim (không qua retrieval).
User mới (c): hệ thống chỉ biết n rating đầu (n = 5, 20, toàn bộ) như E21; lai chuyển dịch: lai trọng số nếu
user có >= 10 phim thích trong phần đã biết (ngưỡng từ E21), ngược lại Bayes.
"""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import itertools
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import (load, evaluate, per_user_time_split, rolling_windows, cluster_bootstrap, rank_metrics,
                    POSITIVE)
from content import ContentModel
from features import movie_years, decade_terms
from item_cf import ItemSim
from ranking import Context, SOURCES, minmax, rank_top

SEEDS = (0, 1, 2, 3, 4)
K = 200
TUNE_PARTS = ("30%", "40%", "50%", "60%")
ratings, movies = load()
years = movie_years(movies)
cm = ContentModel(movies, use_tags=False, extra_terms=decade_terms(movies))
GRID = [np.array(c) / 10 for c in itertools.product(range(11), repeat=len(SOURCES)) if sum(c) == 10]
assert len(GRID) == 1001
EQUAL = np.full(len(SOURCES), 1 / len(SOURCES))


def year_of(ts):
    return pd.to_datetime(ts, unit="s").year


def hist_of(df):
    return {u: (g.movieId.to_numpy(), g.rating.to_numpy(np.float64)) for u, g in df.groupby("userId")}


# store[(proto, part, seed, n)] = {u: (cands, Fn, extra)}; extra: dict lists cho hệ thống không qua ranking
store, truth_by, fullrank = {}, {}, {}
t0 = time.perf_counter()
windows = rolling_windows(ratings)
for lab, a, b in windows:
    users = sorted(set(b[b.rating >= POSITIVE].userId) & set(a.userId))
    seen = a.groupby("userId").movieId.apply(set).to_dict()
    hist = hist_of(a)
    sim = ItemSim(a)
    for s in SEEDS:
        ctx = Context(a, cm, years, year_of(b.timestamp.min()), seed=s, sim=sim)
        d = {}
        for u in users:
            cands, F = ctx.features(*hist[u], seen[u], K)
            d[u] = (cands, minmax(F), {"Bayes m=100": [m for m in ctx.bayes_rank if m not in seen[u]][:10]})
        store[("(b)", lab, s, None)] = d
    truth_by[("(b)", lab)] = (b[b.rating >= POSITIVE].groupby("userId").movieId.apply(set).to_dict())
print(f"E23 (b): đặc trưng xong trong {time.perf_counter() - t0:.0f} s")


def fast_recall(key_list, beta):
    vals = []
    for key in key_list:
        proto, part = key[0], key[1]
        tr = truth_by[(proto, part)]
        for u, (cands, Fn, _) in store[key].items():
            rel = tr[u]
            top = rank_top(cands, Fn, beta)
            vals.append(rank_metrics([1 if m in rel else 0 for m in top], len(rel), 10)["recall"])
    return float(np.mean(vals))


tune_keys = [("(b)", p, s, None) for p in TUNE_PARTS for s in SEEDS]
t0 = time.perf_counter()
scores = np.array([fast_recall(tune_keys, b) for b in GRID])
best = GRID[int(np.argmax(scores))]
print(f"E23 chọn β trên 4 mốc đầu của (b) ({time.perf_counter() - t0:.0f} s): tốt nhất "
      + ", ".join(f"{n} {w:.1f}" for n, w in zip(SOURCES, best)) + f" (Recall@10 {scores.max():.4f});"
      f" đều 0.2: {fast_recall(tune_keys, EQUAL):.4f}")
top5 = np.argsort(-scores)[:5]
print("   5 bộ tốt nhất: " + " | ".join(
    "(" + ", ".join(f"{w:.1f}" for w in GRID[i]) + f") {scores[i]:.4f}" for i in top5))
for j, n in enumerate(SOURCES):
    one = np.eye(len(SOURCES))[j]
    print(f"   chỉ {n}: {fast_recall(tune_keys, one):.4f}")

# ---------- (c) từng user, kèm user mới và chấm toàn bộ ----------
NS = (5, 20, None)
tr9, te9 = per_user_time_split(ratings)
tr9 = tr9.sort_values(["userId", "timestamp", "movieId"], kind="stable")
t_u = te9.groupby("userId").timestamp.min()
snap = (pd.to_datetime(t_u, unit="s").dt.to_period("Q").dt.start_time - pd.Timestamp(0)) // pd.Timedelta(seconds=1)
assert (snap <= t_u).all() and (snap > t_u - 92 * 86400).all()
r_sorted = ratings.sort_values("timestamp", kind="stable")
rt = r_sorted.timestamp.to_numpy()
seen9 = tr9.groupby("userId").movieId.apply(set).to_dict()
eval_users = sorted(set(te9[te9.rating >= POSITIVE].userId) & set(seen9))
hist_n = {n: hist_of(tr9 if n is None else tr9.groupby("userId", sort=False).head(n)) for n in NS}
truth_by[("(c)", "")] = te9[te9.rating >= POSITIVE].groupby("userId").movieId.apply(set).to_dict()
t0 = time.perf_counter()
for s in SEEDS:
    for n in NS:
        store[("(c)", "", s, n)] = {}
    fullrank[s] = {}
for s_, us in pd.Series(eval_users, index=snap.loc[eval_users].to_numpy()).groupby(level=0):
    before = r_sorted.iloc[: np.searchsorted(rt, s_, side="left")]
    sim = ItemSim(before)
    for s in SEEDS:
        ctx = Context(before, cm, years, year_of(s_), seed=s, sim=sim)
        for u in us:
            bay = [m for m in ctx.bayes_rank if m not in seen9[u]][:10]
            for n in NS:
                h = hist_n[n].get(u, (np.array([], int), np.array([])))
                cands, F = ctx.features(*h, seen9[u], K)
                nl = int((np.asarray(h[1]) >= POSITIVE).sum())
                store[("(c)", "", s, n)][u] = (cands, minmax(F), {"Bayes m=100": bay, "n_likes": nl})
            cands, F = ctx.features(*hist_n[None][u], seen9[u], K, full=True)
            fullrank[s][u] = rank_top(cands, minmax(F), best)
print(f"E23 (c): đặc trưng xong trong {time.perf_counter() - t0:.0f} s")


# ---------- Chấm bằng evaluate() ----------
def lists_for(key, kind):
    out = {}
    for u, (cands, Fn, extra) in store[key].items():
        if kind == "Bayes m=100":
            out[u] = extra["Bayes m=100"]
        elif kind == "thứ tự retrieval":
            out[u] = cands[:10].tolist()
        elif kind == "lai đều":
            out[u] = rank_top(cands, Fn, EQUAL)
        elif kind == "lai đã chọn":
            out[u] = rank_top(cands, Fn, best)
        elif kind == "chuyển dịch":
            out[u] = rank_top(cands, Fn, best) if extra.get("n_likes", 99) >= 10 else extra["Bayes m=100"]
        elif kind.startswith("chỉ "):
            out[u] = rank_top(cands, Fn, np.eye(len(SOURCES))[SOURCES.index(kind[4:])])
    return out


SYSTEMS = (["Bayes m=100", "thứ tự retrieval"] + [f"chỉ {n}" for n in SOURCES]
           + ["lai đều", "lai đã chọn"])
rows = []


def add(lists, train, test, proto, part, name, seed, n="toàn bộ"):
    r = evaluate(lambda u, seen, k, L=lists: L[u][:k], train, test)
    rows.append(pd.DataFrame({"protocol": proto, "part": part, "system": name, "seed": seed, "n": n,
                              "user": r["users"], "recall": r["recalls"], "ndcg": r["ndcgs"]}))


for lab, a, b in windows:
    if lab in TUNE_PARTS:
        continue
    for s in SEEDS:
        for name in SYSTEMS:
            add(lists_for(("(b)", lab, s, None), name), a, b, "(b) 3 mốc sau", lab, name, s)
for s in SEEDS:
    for n in NS:
        nl = "toàn bộ" if n is None else str(n)
        for name in SYSTEMS + ["chuyển dịch"]:
            if n is not None and name not in ("Bayes m=100", "lai đã chọn", "chuyển dịch", "chỉ ALS"):
                continue
            add(lists_for(("(c)", "", s, n), name), tr9, te9, "(c) từng user", "", name, s, nl)
    add(fullrank[s], tr9, te9, "(c) từng user", "", "lai đã chọn, chấm mọi phim", s)

df = pd.concat(rows, ignore_index=True)
avg = df.groupby(["protocol", "n", "system", "part", "user"])[["recall", "ndcg"]].mean().reset_index()
summary = {}
for proto in df.protocol.unique():
    for nl in df[df.protocol == proto].n.unique():
        d0 = avg[(avg.protocol == proto) & (avg.n == nl)]
        bay = d0[d0.system == "Bayes m=100"].set_index(["part", "user"]).recall
        als = d0[d0.system == "chỉ ALS"].set_index(["part", "user"]).recall
        print(f"\n-- {proto}, n = {nl}: Recall@10 TB 5 seed (± độ lệch chuẩn) [CI 95%]; chênh so với Bayes"
              f" và với 'chỉ ALS'")
        for name in d0.system.unique():
            d = d0[d0.system == name]
            m, lo, hi = cluster_bootstrap(d.rename(columns={"recall": "value"}))
            sd = df[(df.protocol == proto) & (df.n == nl) & (df.system == name)].groupby("seed").recall.mean()
            dr = d.set_index(["part", "user"]).recall
            bm, blo, bhi = cluster_bootstrap((dr - bay).rename("value").reset_index())
            am, alo, ahi = cluster_bootstrap((dr - als).rename("value").reset_index())
            summary[(proto, nl, name)] = (m, lo, hi, d.ndcg.mean())
            print(f"   {name:28s} {m:.4f} ± {sd.std(ddof=1):.4f} [{lo:.4f}, {hi:.4f}]  ndcg {d.ndcg.mean():.4f}"
                  + ("" if name == "Bayes m=100" else f" | − Bayes {bm:+.4f} [{blo:+.4f}, {bhi:+.4f}]")
                  + ("" if name == "chỉ ALS" or als.empty else f" | − ALS {am:+.4f} [{alo:+.4f}, {ahi:+.4f}]"))

# ---------- Thời gian: chấm toàn bộ so với chỉ chấm ứng viên (toàn bộ dữ liệu, seed 0) ----------
seen_all = ratings.groupby("userId").movieId.apply(set).to_dict()
hist_all = hist_of(ratings.sort_values(["userId", "timestamp"], kind="stable"))
t0 = time.perf_counter()
ctx = Context(ratings, cm, years, year_of(ratings.timestamp.max()), seed=0)
t_fit = time.perf_counter() - t0
users_all = sorted(seen_all)
timing = {}
for full in (False, True):
    t_feat = t_rank = 0.0
    n_c = []
    for u in users_all:
        t1 = time.perf_counter()
        cands, F = ctx.features(*hist_all[u], seen_all[u], K, full=full)
        t2 = time.perf_counter()
        rank_top(cands, minmax(F), best)
        t3 = time.perf_counter()
        t_feat += t2 - t1
        t_rank += t3 - t2
        n_c.append(len(cands))
    timing["chấm mọi phim" if full else "retrieval + chấm 200 ứng viên"] = (
        t_feat / len(users_all) * 1000, t_rank / len(users_all) * 1000, np.mean(n_c))
print(f"\nE23 thời gian (toàn bộ dữ liệu, 610 user, seed 0; tiền xử lý chung: ALS + sim + Bayes + index {t_fit:.2f} s):")
for k_, (f_, r_, nc) in timing.items():
    print(f"   {k_:32s}: {nc:.0f} phim được chấm / user; tạo ứng viên + đặc trưng {f_:.2f} ms/user;"
          f" kết hợp + sắp xếp {r_:.3f} ms/user")

# ---------- Hình ----------
fig, axes = plt.subplots(1, 3, figsize=(19, 4.8), gridspec_kw={"width_ratios": [1.2, 1.2, 0.9]})
names = SYSTEMS
for ax, (proto, nl) in zip(axes[:2], [("(b) 3 mốc sau", "toàn bộ"), ("(c) từng user", "toàn bộ")]):
    nm = names + (["lai đã chọn, chấm mọi phim"] if proto.startswith("(c)") else [])
    v = [summary[(proto, nl, n)] for n in nm]
    m = np.array([x[0] for x in v])
    y = np.arange(len(nm))[::-1]
    col = ["0.4", "0.65"] + [f"C{i}" for i in range(len(SOURCES))] + ["C8", "C9", "C7"][: len(nm) - 7]
    ax.barh(y, m, xerr=[m - [x[1] for x in v], [x[2] for x in v] - m], color=col, capsize=2, height=0.7)
    ax.axvline(m[0], color="0.3", ls="--", lw=1)
    ax.set_yticks(y, nm)
    ax.set_xlabel("Recall@10 (CI 95%, TB 5 seed); nét đứt = Bayes")
    ax.set_title(proto)
    ax.spines[["top", "right"]].set_visible(False)
ax = axes[2]
ns = ["5", "20", "toàn bộ"]
for name, col in (("Bayes m=100", "0.4"), ("chỉ ALS", "C0"), ("lai đã chọn", "C9"), ("chuyển dịch", "C3")):
    v = [summary[("(c) từng user", n, name)] for n in ns]
    m = np.array([x[0] for x in v])
    ax.errorbar(range(3), m, yerr=[m - [x[1] for x in v], [x[2] for x in v] - m], fmt="o-", color=col,
                capsize=3, lw=2, label=name)
ax.set_xticks(range(3), ns)
ax.set_xlabel("n = số rating đầu tiên hệ thống biết")
ax.set_ylabel("Recall@10, (c)")
ax.set_title("User mới (c): lai chuyển dịch\n≥ 10 phim thích → lai, ngược lại Bayes")
ax.legend(frameon=False, fontsize=8)
ax.spines[["top", "right"]].set_visible(False)
fig.suptitle("E23: tầng ranking xếp lại 200 ứng viên (lai trọng số [L7 tr.11 đến 13]); β = ("
             + ", ".join(f"{n} {w:.1f}" for n, w in zip(SOURCES, best)) + ")")
plt.tight_layout()
plt.savefig("Figure/e23_ranking.png", dpi=150)
plt.close(fig)
