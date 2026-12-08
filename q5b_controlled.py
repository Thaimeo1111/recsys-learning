"""Q5b (bổ sung): so nhóm độ dài lịch sử có kiểm soát P_u (số phim thích trong test).

Chạy: MPLBACKEND=Agg .venv/bin/python q5b_controlled.py

Vấn đề: ở chia ngẫu nhiên và E9, user lịch sử dài cũng có nhiều phim thích trong test hơn
(P_u lớn), nên dễ trúng hơn; so nhóm bị lẫn với P_u.
Hai cách kiểm soát, chỉ cho popularity (Q5 hỏi về popularity):
1. Cố định P: user có >= P phim thích trong test giữ ngẫu nhiên đúng P phim làm đáp án
   (P = 5 và 10, 5 seed lấy mẫu), dùng common.evaluate_fixed_relevant.
2. Phân tầng: so nhóm bên trong cùng khoảng P_u (1-4, 5-9, 10-19, >= 20), dùng P_u thật.
Bốn cách chia: time_split (Q5 gốc), gộp 7 mốc (E8), theo từng user không rò rỉ (E9 ii),
random_split 5 seed (42..46). Bộ lọc `not in seen` bật. CI 95%: bootstrap theo user.
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import (load, evaluate, time_split, random_split, per_user_time_split, rolling_windows,
                    evaluate_fixed_relevant, cluster_bootstrap, HIST_BINS, HIST_LABELS, POSITIVE)
from baselines import popularity_ranking, make_recommender

P_VALUES = [5, 10]
PU_BINS = [1, 5, 10, 20, np.inf]
PU_LABELS = ["P_u 1-4", "P_u 5-9", "P_u 10-19", "P_u ≥ 20"]


def with_hist(df, train):
    hist = train.groupby("userId").size()
    df = df.copy()
    df["group"] = pd.cut(hist.loc[df.user].to_numpy(), HIST_BINS, labels=HIST_LABELS, right=False)
    return df


def pop_rec(train):
    return make_recommender(popularity_ranking(train))


def asof_popularity(ratings, t_u):
    """E9 (ii): mỗi user một bảng popularity chỉ từ rating trước t_u."""
    likes = ratings[ratings.rating >= POSITIVE].sort_values("timestamp", kind="stable")
    lt = likes.timestamp.to_numpy()
    cache = {u: make_recommender(likes.iloc[: np.searchsorted(lt, t, side="left")]
                                 .movieId.value_counts().index.tolist())
             for u, t in t_u.items()}
    return lambda u, seen, k: cache[u](u, seen, k)


ratings, _ = load()

# Mỗi cấu hình: danh sách (nhãn phụ, train, test, recommend_fn); điểm các phần được gộp lại
configs = {}
tr, te = time_split(ratings)
configs["time_split (Q5 gốc)"] = [("", tr, te, pop_rec(tr))]
configs["gộp 7 mốc (E8)"] = [(lab, a, b, pop_rec(a)) for lab, a, b in rolling_windows(ratings)]
tr9, te9 = per_user_time_split(ratings)
configs["từng user, không rò rỉ (E9 ii)"] = [
    ("", tr9, te9, asof_popularity(ratings, te9.groupby("userId").timestamp.min()))]
configs["random_split 5 seed"] = [(str(s), *random_split(ratings, seed=s)) for s in [42, 43, 44, 45, 46]]
configs["random_split 5 seed"] = [(lab, a, b, pop_rec(a)) for lab, a, b in configs["random_split 5 seed"]]

results = {}
for cname, parts in configs.items():
    print(f"\n=== {cname}")
    # Không kiểm soát (P_u thật) để đối chiếu, và cố định P
    for P in [None] + P_VALUES:
        frames = []
        for lab, a, b, fn in parts:
            if P is None:
                res = evaluate(fn, a, b)
                f = pd.DataFrame({"user": res["users"], "recall": res["recalls"],
                                  "ndcg": res["ndcgs"], "p_u": res["n_relevant"]})
            else:
                f = evaluate_fixed_relevant(fn, a, b, n_rel=P)
            f = with_hist(f, a)
            f["part"] = lab
            frames.append(f)
        df = pd.concat(frames, ignore_index=True)
        tag = "P_u thật" if P is None else f"cố định P = {P}"
        cells = []
        for lab in HIST_LABELS:
            d = df[df.group == lab].rename(columns={"recall": "value"})
            if len(d) >= 3:
                m, lo, hi = cluster_bootstrap(d)
                results[(cname, tag, lab)] = (m, lo, hi, len(d), d.p_u.mean())
                cells.append(f"{lab}: {m:.4f} [{lo:.4f}, {hi:.4f}] (n={len(d)}, TB P_u {d.p_u.mean():.1f})")
            else:
                cells.append(f"{lab}: n={len(d)} (quá ít)")
        print(f"  {tag:14s} | " + " | ".join(cells))
        if P is None:
            full = df
    # Phân tầng theo P_u thật
    full["pu_bin"] = pd.cut(full.p_u, PU_BINS, labels=PU_LABELS, right=False)
    tab = full.pivot_table(index="pu_bin", columns="group", values="recall", aggfunc="mean",
                           observed=False)
    cnt = full.pivot_table(index="pu_bin", columns="group", values="recall", aggfunc="size",
                           observed=False)
    print("  phân tầng theo P_u thật: Recall@10 TB (số lượt)")
    for pb in PU_LABELS:
        print(f"    {pb:10s} " + "  ".join(
            f"{g}: {tab.loc[pb, g]:.3f} ({cnt.loc[pb, g]:.0f})" if cnt.loc[pb, g] > 0 else f"{g}: - (0)"
            for g in HIST_LABELS))
    corr = full[["p_u"]].assign(h=full.group.cat.codes).corr(method="spearman").iloc[0, 1]
    print(f"  tương quan hạng (Spearman) giữa nhóm lịch sử và P_u: {corr:+.2f}")

# --- Hình: cố định P = 5, Recall@10 theo nhóm, 4 cách chia ---
fig, axes = plt.subplots(1, 2, figsize=(13, 4.3), sharey=True)
names = list(configs)
w = 0.2
for ax, tag in zip(axes, ["P_u thật", "cố định P = 5"]):
    x = np.arange(len(HIST_LABELS))
    for i, cname in enumerate(names):
        vals = [results.get((cname, tag, lab)) for lab in HIST_LABELS]
        m = np.array([v[0] if v else np.nan for v in vals])
        err = np.array([[v[0] - v[1] if v else 0 for v in vals], [v[2] - v[0] if v else 0 for v in vals]])
        ax.bar(x + (i - 1.5) * w, m, w - 0.03, yerr=err, capsize=3, color=f"C{i}", label=cname)
    ax.set_xticks(x, HIST_LABELS)
    ax.set_xlabel("số phim user đã chấm trong train")
    ax.set_title("Không kiểm soát (P_u thật)" if tag == "P_u thật"
                 else "Cố định P = 5 phim thích mỗi user")
    ax.grid(axis="y", alpha=0.3)
    ax.spines[["top", "right"]].set_visible(False)
axes[0].set_ylabel("Recall@10 của popularity")
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=4, fontsize=9, frameon=False)
fig.suptitle("Q5b: popularity theo nhóm độ dài lịch sử, trước và sau khi cố định P_u (thanh lỗi = CI 95%)")
plt.tight_layout(rect=(0, 0.07, 1, 1))
plt.savefig("Figure/q5b_controlled.png", dpi=150)
plt.close(fig)
