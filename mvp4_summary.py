"""E26 (Ngày 24): Recall@10 so với độ đa dạng cho hệ thống tiêu biểu của mọi giai đoạn, cùng một cách chấm.

Chạy: MPLBACKEND=Agg .venv/bin/python mvp4_summary.py
Cách chấm (c) từng user, không rò rỉ (E9 ii), 592 user; mọi hệ thống tính lại trong script này.
Hệ thống:
  MVP 0: popularity, Bayes m = 100, khung 12 tháng (theo t_u, như E18);
  MVP 1: Rocchio chỉ thể loại (E12), item-item co ≥ 20, k = 30, tổng (E13), user-user Pearson + sig50, k = 20, tổng (E15);
  MVP 2: ALS "thích" 32 factors (E18);
  MVP 3: retrieval 200 + lai trọng số đều (E23);
  MVP 4: + MMR sim thể loại λ = 0.8, + MMR sim ALS λ = 0.5 (E25).
  Hệ thống có ALS: 5 seed, chỉ số lấy TB qua seed.
Độ đa dạng: ILS thể loại (thấp = đa dạng), độ phủ catalog, % ô Long Tail (ngoài 20% phim nhiều lượt thích nhất),
số rating TB của phim được gợi ý (thấp = ít phổ biến).
"""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import load, evaluate, per_user_time_split, cluster_bootstrap, POSITIVE
from baselines import bayes_ranking, window_ranking
from content import ContentModel, make_rocchio
from features import movie_years, decade_terms
from item_cf import ItemSim, ItemKNN
from user_cf import UserData, UserKNN
from mf import history_of
from ranking import Context, minmax
from diversity import mmr, ils, unit_rows

SEEDS = (0, 1, 2, 3, 4)
ratings, movies = load()
years = movie_years(movies)
cm = ContentModel(movies, use_tags=False, extra_terms=decade_terms(movies))
cg = ContentModel(movies, use_tags=False)
like_all = ratings[ratings.rating >= POSITIVE].movieId.value_counts()
head = set(like_all.index[: int(0.2 * ratings.movieId.nunique())])
cnt = ratings.movieId.value_counts()
first_seen = ratings.groupby("movieId").timestamp.min()
cand_time = first_seen.reindex(cg.movie_ids).fillna(np.inf).to_numpy()

tr9, te9 = per_user_time_split(ratings)
tr9 = tr9.sort_values(["userId", "timestamp", "movieId"], kind="stable")
t_u = te9.groupby("userId").timestamp.min()
snap = (pd.to_datetime(t_u, unit="s").dt.to_period("Q").dt.start_time - pd.Timestamp(0)) // pd.Timedelta(seconds=1)
r_sorted = ratings.sort_values("timestamp", kind="stable")
rt = r_sorted.timestamp.to_numpy()
likes = ratings[ratings.rating >= POSITIVE].sort_values("timestamp", kind="stable")
lt = likes.timestamp.to_numpy()
seen9 = tr9.groupby("userId").movieId.apply(set).to_dict()
hist9 = history_of(tr9)
eval_users = sorted(set(te9[te9.rating >= POSITIVE].userId) & set(seen9))

pop_cache, asof = {}, {}


def asof_pop(u):
    t = t_u[u]
    if t not in pop_cache:
        pop_cache[t] = likes.iloc[: np.searchsorted(lt, t, side="left")].movieId.value_counts().index.tolist()
    return pop_cache[t]


def asof_rank(kind, u):
    key = (kind, t_u[u])
    if key not in asof:
        df = r_sorted.iloc[: np.searchsorted(rt, t_u[u], side="left")]
        asof[key] = bayes_ranking(df, 100) if kind == "bayes" else window_ranking(df, 12)
    return asof[key]


lists = {}                                    # (system, seed, u) -> top-10
t0 = time.perf_counter()
ik = ItemKNN(None, tr9, (20,), (30,), fallback=asof_pop)
uk = UserKNN(None, tr9, (50,), (20,), fallback=asof_pop)
roc = make_rocchio(cg, tr9, candidate_mask=lambda u: cand_time < t_u[u], fallback=asof_pop)
for u in eval_users:
    lists[("popularity", 0, u)] = [m for m in asof_pop(u) if m not in seen9[u]][:10]
    lists[("Bayes m=100", 0, u)] = [m for m in asof_rank("bayes", u) if m not in seen9[u]][:10]
    lists[("khung 12 tháng", 0, u)] = [m for m in asof_rank("window", u) if m not in seen9[u]][:10]
    lists[("Rocchio thể loại", 0, u)] = roc(u, seen9[u], 10)
for s_, us in pd.Series(eval_users, index=snap.loc[eval_users].to_numpy()).groupby(level=0):
    before = r_sorted.iloc[: np.searchsorted(rt, s_, side="left")]
    us = us.tolist()
    sim = ItemSim(before)
    ik.prefill(us, seen9, 10, sim)
    uk.prefill(us, seen9, 10, UserData(before))
    for u in us:
        lists[("item-item", 0, u)] = ik.make((20, 30, "tổng"))(u, seen9[u], 10)
        lists[("user-user", 0, u)] = uk.make((50, 20, "tổng"))(u, seen9[u], 10)
    for s in SEEDS:
        ctx = Context(before, cm, years, pd.to_datetime(s_, unit="s").year, seed=s, sim=sim)
        als = ctx.als                                             # cùng mô hình ALS với tầng ranking
        als.history, als.fallback = hist9, asof_pop
        Yn = unit_rows(ctx.als.Y)
        for u in us:
            lists[("ALS", s, u)] = als(u, seen9[u], 10)
            cands, F = ctx.features(*hist9[u], seen9[u], 200)
            if len(cands) == 0:
                for n in ("lai đều", "lai + MMR thể loại 0.8", "lai + MMR ALS 0.5"):
                    lists[(n, s, u)] = []
                continue
            rel = minmax(F) @ np.full(5, 0.2)
            rel = (rel - rel.min()) / (rel.max() - rel.min()) if rel.max() > rel.min() else rel * 0
            G = cg.X[np.array([cg.index[m] for m in cands], dtype=np.int64)]
            pos = np.array([ctx.inter.iidx.get(m, -1) for m in cands], dtype=np.int64)
            V = np.where(pos[:, None] >= 0, Yn[np.maximum(pos, 0)], 0.0)
            lists[("lai đều", s, u)] = cands[mmr(rel, G, 1.0)].tolist()
            lists[("lai + MMR thể loại 0.8", s, u)] = cands[mmr(rel, G, 0.8)].tolist()
            lists[("lai + MMR ALS 0.5", s, u)] = cands[mmr(rel, V, 0.5)].tolist()
print(f"E26 tạo danh sách xong trong {time.perf_counter() - t0:.0f} s")

SYSTEMS = [("popularity", 0), ("Bayes m=100", 0), ("khung 12 tháng", 0), ("Rocchio thể loại", 1),
           ("item-item", 1), ("user-user", 1), ("ALS", 2), ("lai đều", 3), ("lai + MMR thể loại 0.8", 4),
           ("lai + MMR ALS 0.5", 4)]
rows, summary = [], {}
for name, mvp in SYSTEMS:
    seeds = SEEDS if (name, 1, eval_users[0]) in lists else (0,)
    per_seed, per_user = [], []
    for s in seeds:
        res = evaluate(lambda u, seen, k: lists[(name, s, u)][:k], tr9, te9)
        L = [lists[(name, s, u)] for u in res["users"]]
        flat = [m for x in L for m in x]
        per_seed.append(dict(recall=np.mean(res["recalls"]), ndcg=np.mean(res["ndcgs"]),
                             ils=np.nanmean([ils(cg.X[[cg.index[m] for m in x]]) for x in L if len(x) > 1]),
                             cov=len(set(flat)), tail=np.mean([m not in head for m in flat]),
                             pop=cnt.reindex(flat).mean()))
        per_user.append(pd.Series(res["recalls"], index=res["users"]))
    ps = pd.DataFrame(per_seed)
    pu = pd.concat(per_user, axis=1).mean(axis=1)
    m, lo, hi = cluster_bootstrap(pd.DataFrame({"value": pu.to_numpy(), "user": pu.index}))
    summary[name] = dict(mvp=mvp, recall=m, lo=lo, hi=hi, sd=ps.recall.std(ddof=1) if len(ps) > 1 else 0.0,
                         **{k: ps[k].mean() for k in ("ndcg", "ils", "cov", "tail", "pop")})
    rows.append(pu.rename(name))

print("\nE26 (c) từng user, 592 user; hệ thống có ALS: TB 5 seed (± độ lệch chuẩn)")
print(f"   {'hệ thống':24s} MVP  Recall@10 [CI 95%]          NDCG@10  ILS thể loại  độ phủ  % Long Tail  số rating TB")
for name, _ in SYSTEMS:
    v = summary[name]
    print(f"   {name:24s} {v['mvp']}    {v['recall']:.4f} ± {v['sd']:.4f} [{v['lo']:.4f}, {v['hi']:.4f}]"
          f"  {v['ndcg']:.4f}   {v['ils']:.3f}         {v['cov']:5.0f}   {v['tail']:6.1%}       {v['pop']:.0f}")

# ---------- Hình: scatter ----------
fig, axes = plt.subplots(1, 3, figsize=(18, 5.2))
COL = {0: "0.45", 1: "C1", 2: "C0", 3: "C9", 4: "C3"}
MK = {0: "o", 1: "s", 2: "D", 3: "^", 4: "P"}
OFFSET = {("ils", "popularity"): (6, -8), ("ils", "Bayes m=100"): (6, 4), ("ils", "ALS"): (-22, -14),
          ("ils", "item-item"): (6, -10), ("ils", "khung 12 tháng"): (6, -2), ("ils", "user-user"): (6, 6),
          ("ils", "lai + MMR thể loại 0.8"): (6, 6), ("ils", "lai đều"): (6, 2),
          ("pop", "ALS"): (6, 6), ("pop", "lai + MMR ALS 0.5"): (6, -10), ("pop", "item-item"): (6, -10),
          ("pop", "khung 12 tháng"): (-75, 4), ("cov", "ALS"): (6, 6), ("cov", "lai + MMR ALS 0.5"): (-40, -14)}
for ax, key, lab in [(axes[0], "ils", "ILS thể loại (thấp hơn = đa dạng hơn trong danh sách)"),
                     (axes[1], "cov", "độ phủ catalog (số phim khác nhau gợi ý cho 592 user)"),
                     (axes[2], "pop", "số rating TB của phim được gợi ý (thấp hơn = ít phổ biến hơn)")]:
    for name, mvp in SYSTEMS:
        v = summary[name]
        if key == "ils" and v[key] > 0.5:                 # Rocchio: ILS rất cao, ghi chú thay vì kéo dài trục
            ax.text(0.98, 0.04, f"{name}: ILS {v[key]:.3f}, Recall {v['recall']:.4f}\n(nằm ngoài trục, bên phải)",
                    transform=ax.transAxes, ha="right", va="bottom", fontsize=7, color=COL[mvp])
            continue
        ax.errorbar(v[key], v["recall"], yerr=[[v["recall"] - v["lo"]], [v["hi"] - v["recall"]]],
                    fmt=MK[mvp], color=COL[mvp], ms=8, capsize=2, alpha=0.9)
        dx, dy = OFFSET.get((key, name), (5, 3))
        ax.annotate(name, (v[key], v["recall"]), fontsize=7, xytext=(dx, dy), textcoords="offset points")
    if key == "cov":
        ax.set_xscale("log")
    ax.set_ylim(0.012, 0.118)
    ax.set_xlabel(lab, fontsize=9)
    ax.set_ylabel("Recall@10, (c) từng user (CI 95%)")
    ax.spines[["top", "right"]].set_visible(False)
handles = [plt.Line2D([], [], marker=MK[k], color=COL[k], ls="", ms=8, label=f"MVP {k}") for k in range(5)]
fig.legend(handles=handles, frameon=False, fontsize=9, loc="lower center", ncol=5)
fig.suptitle("E26: đánh đổi Recall và đa dạng, mọi giai đoạn, cùng cách chấm (c)")
plt.tight_layout(rect=(0, 0.06, 1, 1))
plt.savefig("Figure/e26_scatter.png", dpi=150)
plt.close(fig)
