"""E12 chẩn đoán: hồ sơ Rocchio có mang tín hiệu không, và vì sao top-10 kém popularity?

Chạy: MPLBACKEND=Agg .venv/bin/python mvp1_rocchio_diag.py
Cách chia theo từng user không rò rỉ (E9 ii), nội dung chỉ thể loại, gamma = 0.
Với mỗi user: ứng viên = phim có rating trước t_u, chưa xem. Với mỗi phim user thích trong test
nằm trong ứng viên, tính thứ hạng phần trăm của nó theo điểm Rocchio và theo điểm popularity
(số lượt thích trước t_u): 0.5 = ngang ngẫu nhiên, 1 = luôn đứng đầu. Bằng điểm tính nửa.
"""
import numpy as np
import pandas as pd
from common import load, per_user_time_split, POSITIVE
from content import ContentModel, rocchio_profile

ratings, movies = load()
tr, te = per_user_time_split(ratings)
t_u = te.groupby("userId").timestamp.min()
model = ContentModel(movies, use_tags=False)
idx = model.index
first_seen = ratings.groupby("movieId").timestamp.min().reindex(model.movie_ids).fillna(np.inf).to_numpy()
likes = ratings[ratings.rating >= POSITIVE].sort_values("timestamp", kind="stable")
lt = likes.timestamp.to_numpy()
pos_tr = tr[tr.rating >= POSITIVE].groupby("userId").movieId.apply(list).to_dict()
seen = tr.groupby("userId").movieId.apply(set).to_dict()
liked_te = te[te.rating >= POSITIVE].groupby("userId").movieId.apply(list).to_dict()


def pct_rank(scores, target):
    """Tỉ lệ ứng viên có điểm thấp hơn target (bằng điểm tính nửa)."""
    return (np.sum(scores < target) + 0.5 * (np.sum(scores == target) - 1)) / (len(scores) - 1)


rows = []
for u, items in liked_te.items():
    if u not in pos_tr:
        continue
    cand = first_seen < t_u[u]
    cand[[idx[m] for m in seen[u] if m in idx]] = False
    q = rocchio_profile(model.X, [idx[m] for m in pos_tr[u] if m in idx])
    s_roc = model.X @ q
    pc = likes.iloc[: np.searchsorted(lt, t_u[u], side="left")].movieId.value_counts()
    s_pop = pc.reindex(model.movie_ids).fillna(0).to_numpy()
    c_idx = np.flatnonzero(cand)
    for m in items:
        if m in idx and cand[idx[m]]:
            i = idx[m]
            rows.append({"user": u, "roc": pct_rank(s_roc[c_idx], s_roc[i]),
                         "pop": pct_rank(s_pop[c_idx], s_pop[i]),
                         "n_cand": len(c_idx), "ties_roc": np.mean(s_roc[c_idx] == s_roc[i])})
df = pd.DataFrame(rows)
per_user = df.groupby("user")[["roc", "pop"]].mean()
print(f"E12 chẩn đoán: {len(df)} phim thích trong test (nằm trong ứng viên), {df.user.nunique()} user,"
      f" TB {df.n_cand.mean():.0f} ứng viên mỗi user")
print(f"   thứ hạng phần trăm TB (theo phim): Rocchio {df.roc.mean():.3f}, popularity {df['pop'].mean():.3f}")
print(f"   thứ hạng phần trăm TB (theo user): Rocchio {per_user.roc.mean():.3f}, popularity {per_user['pop'].mean():.3f}")
print(f"   phim thích nằm trong top 1% ứng viên: Rocchio {np.mean(df.roc >= 0.99):.1%}, popularity {np.mean(df['pop'] >= 0.99):.1%}")
print(f"   tỉ lệ ứng viên bằng điểm Rocchio với phim thích (TB): {df.ties_roc.mean():.1%}")
