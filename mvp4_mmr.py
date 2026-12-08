"""E25 (Ngày 23): re-ranking đa dạng bằng MMR trên tầng ranking của MVP 3 (ngoài slides).

Chạy: MPLBACKEND=Agg .venv/bin/python mvp4_mmr.py
Đầu vào: 200 ứng viên và điểm lai trọng số đều (E23) cho mỗi user, cách chấm (c) từng user, 5 seed ALS.
MMR với λ ∈ {1, 0.9, 0.8, 0.7, 0.5, 0.3}; sim = cosine giữa vector item ALS (MMR không dùng thể loại).
Biến thể "MMR thể loại" (λ ∈ {0.9, 0.8, 0.7, 0.5}): sim = cosine TF-IDF thể loại; khi đó ILS thể loại không còn
là thước đo độc lập (MMR tối ưu thẳng nó).
Chỉ số:
  Recall@10, NDCG@10 (common.evaluate);
  ILS thể loại (cosine TF-IDF thể loại, như E13 đến E18) — thước đo độc lập với MMR;
  ILS ALS (cosine vector ALS) — chính thứ MMR giảm;
  độ phủ catalog (số phim khác nhau được gợi ý cho 592 user); % Long Tail (ngoài 20% phim nhiều lượt thích nhất);
  số rating TB của phim được gợi ý (độ phổ biến).
Tham chiếu: Bayes m = 100, item-item (E13) và ALS (E18) cũng đo cùng các chỉ số; item-item để đối chiếu nhận xét
"gợi ý item-item thường không đa dạng" [L2 tr.23].
"""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import load, evaluate, per_user_time_split, cluster_bootstrap, POSITIVE
from content import ContentModel
from features import movie_years, decade_terms
from item_cf import ItemSim
from ranking import Context, minmax, rank_top
from diversity import mmr, ils, unit_rows

SEEDS = (0, 1, 2, 3, 4)
LAMS = (1.0, 0.9, 0.8, 0.7, 0.5, 0.3)
LAMS_G = (0.9, 0.8, 0.7, 0.5)                                    # MMR với sim = cosine thể loại
EQUAL = np.full(5, 0.2)
ratings, movies = load()
years = movie_years(movies)
cm = ContentModel(movies, use_tags=False, extra_terms=decade_terms(movies))
cg = ContentModel(movies, use_tags=False)                       # chỉ thể loại, để đo ILS
like_all = ratings[ratings.rating >= POSITIVE].movieId.value_counts()
head = set(like_all.index[: int(0.2 * ratings.movieId.nunique())])
cnt = ratings.movieId.value_counts()
print(f"E25 Long Tail = ngoài {len(head)} phim nhiều lượt thích nhất (20% phim)")

tr9, te9 = per_user_time_split(ratings)
tr9 = tr9.sort_values(["userId", "timestamp", "movieId"], kind="stable")
t_u = te9.groupby("userId").timestamp.min()
snap = (pd.to_datetime(t_u, unit="s").dt.to_period("Q").dt.start_time - pd.Timestamp(0)) // pd.Timedelta(seconds=1)
r_sorted = ratings.sort_values("timestamp", kind="stable")
rt = r_sorted.timestamp.to_numpy()
seen9 = tr9.groupby("userId").movieId.apply(set).to_dict()
hist = {u: (g.movieId.to_numpy(), g.rating.to_numpy(np.float64)) for u, g in tr9.groupby("userId")}
eval_users = sorted(set(te9[te9.rating >= POSITIVE].userId) & set(seen9))

lists = {}            # (system, seed, u) -> top-10
als_vec = {}          # (seed, movieId) -> vector ALS chuẩn hóa (để đo ILS ALS)
t0 = time.perf_counter()
for s_, us in pd.Series(eval_users, index=snap.loc[eval_users].to_numpy()).groupby(level=0):
    before = r_sorted.iloc[: np.searchsorted(rt, s_, side="left")]
    sim = ItemSim(before)
    for s in SEEDS:
        ctx = Context(before, cm, years, pd.to_datetime(s_, unit="s").year, seed=s, sim=sim)
        Yn = unit_rows(ctx.als.Y)
        for u in us:
            cands, F = ctx.features(*hist[u], seen9[u], 200)
            if len(cands) == 0:
                for lam in LAMS:
                    lists[(f"MMR λ={lam}", s, u)] = []
                for lam in LAMS_G:
                    lists[(f"MMR thể loại λ={lam}", s, u)] = []
                lists[("Bayes m=100", s, u)], lists[("chỉ ALS", s, u)], lists[("chỉ item-item", s, u)] = [], [], []
                continue
            Fn = minmax(F)
            rel = Fn @ EQUAL
            rel = (rel - rel.min()) / (rel.max() - rel.min()) if rel.max() > rel.min() else rel * 0
            pos = np.array([ctx.inter.iidx.get(m, -1) for m in cands], dtype=np.int64)
            V = np.where(pos[:, None] >= 0, Yn[np.maximum(pos, 0)], 0.0)
            for lam in LAMS:
                lists[(f"MMR λ={lam}", s, u)] = cands[mmr(rel, V, lam)].tolist()
            G = cg.X[np.array([cg.index[m] for m in cands], dtype=np.int64)]
            for lam in LAMS_G:
                lists[(f"MMR thể loại λ={lam}", s, u)] = cands[mmr(rel, G, lam)].tolist()
            lists[("Bayes m=100", s, u)] = [m for m in ctx.bayes_rank if m not in seen9[u]][:10]
            lists[("chỉ ALS", s, u)] = rank_top(cands, Fn, np.eye(5)[0])
            lists[("chỉ item-item", s, u)] = rank_top(cands, Fn, np.eye(5)[3])
            for key in (("chỉ ALS", "chỉ item-item", "Bayes m=100") + tuple(f"MMR λ={l}" for l in LAMS)
                        + tuple(f"MMR thể loại λ={l}" for l in LAMS_G)):
                for m in lists[(key, s, u)]:
                    j = ctx.inter.iidx.get(m)
                    als_vec.setdefault((s, u, m), Yn[j] if j is not None else np.zeros(Yn.shape[1]))
print(f"E25 xếp hạng xong trong {time.perf_counter() - t0:.0f} s")

SYSTEMS = (["Bayes m=100", "chỉ item-item", "chỉ ALS"] + [f"MMR λ={l}" for l in LAMS]
           + [f"MMR thể loại λ={l}" for l in LAMS_G])
rows, stats = [], []
for name in SYSTEMS:
    for s in SEEDS:
        res = evaluate(lambda u, seen, k: lists[(name, s, u)][:k], tr9, te9)
        rows.append(pd.DataFrame({"system": name, "seed": s, "user": res["users"], "recall": res["recalls"],
                                  "ndcg": res["ndcgs"]}))
        L = [lists[(name, s, u)] for u in res["users"]]
        flat = [m for x in L for m in x]
        ils_g = np.nanmean([ils(cg.X[[cg.index[m] for m in x]]) for x in L if len(x) > 1])
        ils_a = np.nanmean([ils(np.array([als_vec[(s, u, m)] for m in x])) for u, x in zip(res["users"], L)
                            if len(x) > 1])
        stats.append({"system": name, "seed": s, "ILS thể loại": ils_g, "ILS ALS": ils_a,
                      "độ phủ": len(set(flat)), "Long Tail": np.mean([m not in head for m in flat]),
                      "số rating TB": cnt.reindex(flat).mean()})
df = pd.concat(rows, ignore_index=True)
st = pd.DataFrame(stats).groupby("system").agg(["mean", "std"])
avg = df.groupby(["system", "user"])[["recall", "ndcg"]].mean().reset_index()
base = avg[avg.system == "MMR λ=1.0"].set_index("user").recall
print("\nE25 (c) từng user, TB 5 seed (± độ lệch chuẩn qua seed): Recall@10 [CI 95%] | chênh so với λ = 1 (không MMR)"
      " | NDCG@10 | ILS thể loại | ILS ALS | độ phủ | % Long Tail | số rating TB")
summary = {}
for name in SYSTEMS:
    d = avg[avg.system == name]
    m, lo, hi = cluster_bootstrap(d.rename(columns={"recall": "value"}))
    dm, dlo, dhi = cluster_bootstrap((d.set_index("user").recall - base).rename("value").reset_index())
    sd = df[df.system == name].groupby("seed").recall.mean().std(ddof=1)
    x = st.loc[name]
    summary[name] = dict(recall=m, lo=lo, hi=hi, ndcg=d.ndcg.mean(), ils_g=x[("ILS thể loại", "mean")],
                         ils_a=x[("ILS ALS", "mean")], cov=x[("độ phủ", "mean")], tail=x[("Long Tail", "mean")],
                         pop=x[("số rating TB", "mean")])
    print(f"   {name:22s} {m:.4f} ± {sd:.4f} [{lo:.4f}, {hi:.4f}]"
          + ("" if name == "MMR λ=1.0" else f" | {dm:+.4f} [{dlo:+.4f}, {dhi:+.4f}]")
          + f" | {d.ndcg.mean():.4f} | {summary[name]['ils_g']:.3f} | {summary[name]['ils_a']:.3f}"
          f" | {summary[name]['cov']:.0f} | {summary[name]['tail']:.1%} | {summary[name]['pop']:.0f}")

# ---------- Hình ----------
fig, axes = plt.subplots(1, 3, figsize=(17, 4.6))
mm = [f"MMR λ={l}" for l in LAMS]
for ax, key, lab in [(axes[0], "ils_g", "ILS thể loại (thấp = đa dạng)"), (axes[1], "ils_a", "ILS vector ALS"),
                     (axes[2], "cov", "độ phủ catalog (số phim khác nhau)")]:
    x = [summary[n][key] for n in mm]
    y = [summary[n]["recall"] for n in mm]
    ax.plot(x, y, "o-", color="C9", lw=2, label="lai + MMR (sim ALS)")
    for n, xi, yi in zip(LAMS, x, y):
        ax.annotate(f"λ={n}", (xi, yi), fontsize=8, xytext=(4, 3), textcoords="offset points")
    mg = ["MMR λ=1.0"] + [f"MMR thể loại λ={l}" for l in LAMS_G]
    xg = [summary[n][key] for n in mg]
    yg = [summary[n]["recall"] for n in mg]
    ax.plot(xg, yg, "s--", color="C1", lw=1.5, label="lai + MMR (sim thể loại)")
    for n, xi, yi in zip((1.0,) + LAMS_G, xg, yg):
        ax.annotate(f"λ={n}", (xi, yi), fontsize=7, xytext=(4, -9), textcoords="offset points", color="C1")
    for n, c in (("Bayes m=100", "0.3"), ("chỉ item-item", "C2"), ("chỉ ALS", "C0")):
        ax.scatter(summary[n][key], summary[n]["recall"], color=c, s=60, label=n, zorder=3)
    ax.set_xlabel(lab)
    ax.set_ylabel("Recall@10, (c), TB 5 seed")
    ax.legend(frameon=False, fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
fig.suptitle("E25: đánh đổi Recall và đa dạng khi re-rank bằng MMR (ngoài slides)")
plt.tight_layout()
plt.savefig("Figure/e25_mmr.png", dpi=150)
plt.close(fig)
