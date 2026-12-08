"""E5 (Ngày 6): chia ngẫu nhiên so với chia theo thời gian.

Chạy: MPLBACKEND=Agg .venv/bin/python e5_split.py
Mọi hệ thống dựng lại từ train của từng cách chia; bộ lọc `not in seen` luôn bật.
Hệ thống giống mvp0-popularity.py: popularity (đếm lượt thích), Bayes m = 100, random.
"""
import numpy as np
import pandas as pd
from common import load, time_split, random_split, evaluate, POSITIVE
from baselines import popularity_ranking, bayes_ranking, make_recommender, make_random

SEEDS = [42, 43, 44, 45, 46]
KEYS = ["recall@k", "ndcg@k", "mrr@k", "map@k"]


def build_systems(train, rand_seed):
    return {"popularity": make_recommender(popularity_ranking(train)),
            "bayes m=100": make_recommender(bayes_ranking(train, 100)),
            "random": make_random(train, rand_seed)}


def run(train, test, rand_seed):
    return {name: evaluate(fn, train, test) for name, fn in build_systems(train, rand_seed).items()}


ratings, _ = load()

# Theo thời gian: một cách chia cố định; random recommender chạy 5 seed
tr, te = time_split(ratings)
time_runs = [run(tr, te, s) for s in SEEDS]

# Ngẫu nhiên: 5 seed chia (42..46), random recommender dùng cùng seed
rand_runs = [run(*random_split(ratings, seed=s), s) for s in SEEDS]


def summary(runs, name):
    out = {}
    for key in KEYS:
        vals = [r[name][key] for r in runs]
        out[key] = (np.mean(vals), np.std(vals))
    out["users"] = (np.mean([r[name]["users_evaluated"] for r in runs]),
                    np.mean([r[name]["users_skipped_cold"] for r in runs]))
    return out


print(f"E5 time_split: train {len(tr)}, test {len(te)} dòng")
tr42, te42 = random_split(ratings, seed=42)
print(f"E5 random_split seed 42: train {len(tr42)}, test {len(te42)} dòng")
for name in ["popularity", "bayes m=100", "random"]:
    for label, runs in [("time  ", time_runs), ("random", rand_runs)]:
        s = summary(runs, name)
        cells = "  ".join(f"{k} {s[k][0]:.4f} ± {s[k][1]:.4f}" for k in KEYS)
        print(f"E5 {name:12s} {label}: {cells} | users {s['users'][0]:.0f}, cold {s['users'][1]:.0f}")

# Vì sao khác (1): lượt thích trong test vào phim train đã thấy hay phim mới.
# Đếm theo lượt thích, theo phim khác nhau, và riêng user được chấm (có lịch sử trong train).
def liked_stats(a, b):
    liked = b[b.rating >= POSITIVE]
    items, hist_users = set(a.movieId), set(a.userId)
    movies = set(liked.movieId)
    ev = liked[liked.userId.isin(hist_users)]
    return {"likes": len(liked), "likes_in": int(liked.movieId.isin(items).sum()),
            "movies": len(movies), "movies_in": len(movies & items),
            "users_test": b.userId.nunique(), "users_liked": liked.userId.nunique(),
            "users_eval": ev.userId.nunique(), "ev_likes": len(ev),
            "ev_in": int(ev.movieId.isin(items).sum())}


def show_liked(label, s):
    new = s["likes"] - s["likes_in"]
    print(f"E5 {label}: {s['likes']} lượt thích trong test, {s['likes_in']} ({s['likes_in'] / s['likes']:.1%})"
          f" vào phim có trong train, {new} vào phim mới")
    print(f"   phim khác nhau: {s['movies']}, có trong train {s['movies_in']}"
          f" ({s['movies_in'] / s['movies']:.1%}), mới {s['movies'] - s['movies_in']}")
    print(f"   user có rating trong test {s['users_test']}, có lượt thích {s['users_liked']}"
          f" (TB {s['likes'] / s['users_liked']:.1f} lượt thích/user), được chấm {s['users_eval']}:"
          f" {s['ev_likes']} lượt thích, {s['ev_in']} ({s['ev_in'] / s['ev_likes']:.1%}) vào phim có trong train,"
          f" {s['ev_likes'] - s['ev_in']} vào phim mới")


show_liked("time", liked_stats(tr, te))
show_liked("random 42", liked_stats(tr42, te42))
r_stats = [liked_stats(*random_split(ratings, seed=s)) for s in SEEDS]
share = [s["likes_in"] / s["likes"] for s in r_stats]
print(f"E5 random 5 seed: {np.mean(share):.2%} ± {np.std(share):.2%} lượt thích vào phim có trong train;"
      f" phim mới {min(s['likes'] - s['likes_in'] for s in r_stats)} đến"
      f" {max(s['likes'] - s['likes_in'] for s in r_stats)} lượt thích;"
      f" lượt thích {min(s['likes'] for s in r_stats)} đến {max(s['likes'] for s in r_stats)}")

# Vì sao khác (2): user nào có mặt trong test. Phần lớn user chỉ hoạt động rất ngắn,
# nên test theo thời gian (20% rating cuối) chỉ chứa ít user, và đa số là user mới.
span = ratings.groupby("userId").timestamp.agg(lambda t: (t.max() - t.min()) / 86400)
print(f"E5 tổng {ratings.userId.nunique()} user; khoảng hoạt động (rating đầu đến cuối) trung vị"
      f" {span.median():.1f} ngày; {(span < 1).mean():.1%} user chấm hết trong < 1 ngày")
print(f"E5 time: test từ {pd.to_datetime(te.timestamp.min(), unit='s'):%Y-%m-%d}"
      f" đến {pd.to_datetime(te.timestamp.max(), unit='s'):%Y-%m-%d}")
