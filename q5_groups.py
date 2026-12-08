"""Q5 (Ngày 8): popularity phục vụ nhóm user nào kém nhất?

Chạy: MPLBACKEND=Agg .venv/bin/python q5_groups.py
Tách user theo số phim đã chấm trong TRAIN (độ dài lịch sử), đo Recall@10 / NDCG@10
riêng từng nhóm. Bộ lọc `not in seen` bật. Hai cách chia:
- time_split (chính): popularity toàn bộ train và popularity khung 12 tháng (E6).
- random_split 5 seed (42..46): nhiều user hơn, để kiểm tra xu hướng có giữ không.
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import (load, time_split, random_split, evaluate, by_history_group as by_group,
                    HIST_BINS as BINS, HIST_LABELS as LABELS)
from baselines import popularity_ranking, window_ranking, make_recommender


def popularity_from_ranking(ranking):
    return make_recommender(ranking), ranking


SEEDS = [42, 43, 44, 45, 46]


def show(title, table):
    print(f"Q5 {title}")
    for lab, row in table.iterrows():
        print(f"   {lab:12s} users {row.users:5.0f} | recall {row.recall:.4f} ndcg {row.ndcg:.4f}"
              f" | {row.hit0:.0%} user Recall = 0 | TB phim thích trong test {row.n_rel:.1f}")


ratings, _ = load()

# --- time_split ---
tr, te = time_split(ratings)
pop_fn, pop_rank = popularity_from_ranking(popularity_ranking(tr))
win_fn = make_recommender(window_ranking(tr, 12))
res_t = evaluate(pop_fn, tr, te)
t_pop = by_group(res_t, tr)
t_win = by_group(evaluate(win_fn, tr, te), tr)
show("time_split, popularity toàn bộ train", t_pop)
show("time_split, popularity khung 12 tháng", t_win)

# Chẩn đoán: mỗi nhóm đã xem (trong train) bao nhiêu phim thuộc top 100 popularity,
# và phim gợi ý của popularity nằm ở hạng trung bình bao nhiêu trong bảng xếp hạng toàn cục
seen_t = tr.groupby("userId").movieId.apply(set)
hist_t = tr.groupby("userId").size()
rank_pos = {m: i + 1 for i, m in enumerate(pop_rank)}
top100 = set(pop_rank[:100])
for lab, lo, hi in zip(LABELS, BINS[:-1], BINS[1:]):
    us = [u for u in res_t["users"] if lo <= hist_t[u] < hi]
    seen100 = np.mean([len(seen_t[u] & top100) for u in us])
    depth = np.mean([np.mean([rank_pos[m] for m in pop_fn(u, seen_t[u], 10)]) for u in us])
    print(f"Q5 time_split {lab:12s}: đã xem TB {seen100:.0f}/100 phim top popularity;"
          f" 10 phim được gợi ý nằm ở hạng TB {depth:.0f} của bảng popularity")

# --- random_split, 5 seed ---
tables = []
for s in SEEDS:
    a, b = random_split(ratings, seed=s)
    fn = make_recommender(popularity_ranking(a))
    tables.append(by_group(evaluate(fn, a, b), a))
stack = pd.concat(tables, keys=SEEDS)
r_mean = stack.groupby(level=1, observed=False).mean().reindex(LABELS)
r_std = stack.groupby(level=1, observed=False).std(ddof=0).reindex(LABELS)
show("random_split 5 seed (trung bình), popularity", r_mean)
for lab in LABELS:
    print(f"   độ lệch chuẩn {lab:12s}: recall ± {r_std.loc[lab, 'recall']:.4f},"
          f" ndcg ± {r_std.loc[lab, 'ndcg']:.4f}")

# --- Hình: Recall@10 theo nhóm, ba cấu hình ---
fig, ax = plt.subplots(figsize=(8, 4))
x = np.arange(len(LABELS))
width = 0.26
series = [("time_split, popularity", t_pop.recall, None),
          ("time_split, khung 12 tháng", t_win.recall, None),
          ("random_split, popularity (5 seed)", r_mean.recall, r_std.recall)]
for i, (name, vals, err) in enumerate(series):
    bars = ax.bar(x + (i - 1) * width, vals, width - 0.03, label=name, color=f"C{i}",
                  yerr=err, capsize=3 if err is not None else 0)
    ax.bar_label(bars, fmt="%.3f", fontsize=8, padding=2)
ax.set_xticks(x, [f"{lab}\n(time: {t_pop.users[lab]:.0f} user,"
                  f" random: {r_mean.users[lab]:.0f})" for lab in LABELS])
ax.set_xlabel("số phim user đã chấm trong train")
ax.set_ylabel("Recall@10")
ax.set_title("Popularity theo nhóm độ dài lịch sử user")
ax.spines[["top", "right"]].set_visible(False)
ax.grid(axis="y", alpha=0.3)
ax.legend(fontsize=8, loc="upper left")
plt.tight_layout()
plt.savefig("Figure/q5_recall_by_history.png", dpi=150)
plt.show()
