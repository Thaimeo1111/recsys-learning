"""Các hệ thống gợi ý không cá nhân hóa của MVP 0, dùng chung cho mọi script.

Mỗi hàm *_ranking(train, ...) trả về danh sách movieId đã xếp hạng, CHỈ tính từ train.
make_recommender(ranking) biến danh sách đó thành hàm recommend(u, seen, k) cho evaluate().

- popularity_ranking: đếm lượt thích (rating >= POSITIVE)                  [E1]
- mean_ranking:       rating trung bình, tối thiểu min_count lượt chấm         [E2]
- bayes_ranking:      trung bình Bayes (v·R + m·C)/(v + m), ngoài slides      [E2b]
- window_ranking:     popularity chỉ đếm trong N tháng cuối của train         [E6]
- make_random:        chọn ngẫu nhiên phim chưa xem, có seed                  [E1]
Phim bằng điểm (E2, E2b): nhiều lượt chấm hơn đứng trước, vẫn bằng thì theo movieId.
"""
import random
from common import POSITIVE
from window_filter import window_filter


def popularity_ranking(train):
    return train[train.rating >= POSITIVE].movieId.value_counts().index.tolist()


def movie_stats(train):
    """mean, count của rating theo phim; index đã sắp theo movieId."""
    return train.groupby("movieId").rating.agg(["mean", "count"])


def mean_ranking(train, min_count, stats=None):
    s = movie_stats(train) if stats is None else stats
    s = s[s["count"] >= min_count]
    return s.sort_values(["mean", "count"], ascending=False, kind="stable").index.to_list()


def bayes_scores(train, m, stats=None):
    s = movie_stats(train) if stats is None else stats
    C = train.rating.mean()
    return (s["count"] * s["mean"] + m * C) / (s["count"] + m)


def bayes_ranking(train, m, stats=None):
    s = movie_stats(train) if stats is None else stats
    return (s.assign(score=bayes_scores(train, m, s))
            .sort_values(["score", "count"], ascending=False, kind="stable").index.to_list())


def window_ranking(train, months):
    return popularity_ranking(window_filter(train, months))


def make_recommender(ranking, filter_seen=True):
    """filter_seen=False chỉ dùng cho E3; mặc định luôn lọc phim đã xem."""
    def recommend(u, seen, k):
        return [m for m in ranking if not (filter_seen and m in seen)][:k]
    return recommend


def make_random(train, seed):
    """Random có seed riêng (random.Random(seed) cho cùng chuỗi số như random.seed(seed))."""
    rng = random.Random(seed)
    all_items = train.movieId.unique().tolist()

    def recommend(u, seen, k):
        cands = [m for m in all_items if m not in seen]
        return rng.sample(cands, min(k, len(cands)))
    return recommend


def standard_systems(train, seed=42, m=100, months=12):
    """Bốn hệ thống chuẩn để so ở mọi thí nghiệm sau MVP 0."""
    return {"popularity": make_recommender(popularity_ranking(train)),
            f"bayes m={m}": make_recommender(bayes_ranking(train, m)),
            f"khung {months} tháng": make_recommender(window_ranking(train, months)),
            "random": make_random(train, seed)}
