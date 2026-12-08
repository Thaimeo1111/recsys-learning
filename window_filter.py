"""E6 (Ngày 7): popularity chỉ đếm lượt thích trong N tháng cuối của train.

Chạy: MPLBACKEND=Agg .venv/bin/python window_filter.py
Test giữ nguyên (time_split). `evaluate` vẫn nhận TOÀN BỘ train, nên tập `seen`
và danh sách user cold start không đổi; chỉ phần đếm lượt thích bị giới hạn theo khung.
"""
import pandas as pd

MONTHS = [6, 12, 18, 24]


def window_filter(train, months):
    """Giữ các rating trong `months` tháng cuối của train (tính lùi từ rating cuối cùng)."""
    t = pd.to_datetime(train.timestamp, unit="s")
    return train[t >= t.max() - pd.DateOffset(months=months)]


if __name__ == "__main__":
    # import trong main: baselines.py import window_filter, tránh import vòng
    from common import load, time_split, evaluate, POSITIVE
    from plot import plot_metric_by_param
    from baselines import popularity_ranking, make_recommender

    def popularity_from(df):
        ranking = popularity_ranking(df)
        return make_recommender(ranking), ranking

    ratings, movies = load()
    train, test = time_split(ratings)
    titles = movies.set_index("movieId").title

    base_fn, base_rank = popularity_from(train)
    res_base = evaluate(base_fn, train, test)
    print(f"E6 baseline (toàn bộ train): recall {res_base['recall@k']} ndcg {res_base['ndcg@k']}"
          f" mrr {res_base['mrr@k']} map {res_base['map@k']}"
          f" | users {res_base['users_evaluated']}, cold {res_base['users_skipped_cold']}")

    seen = train.groupby("userId").movieId.apply(set).to_dict()
    results = {}
    for n in MONTHS:
        w = window_filter(train, n)
        fn, rank = popularity_from(w)
        results[n] = r = evaluate(fn, train, test)
        short = sum(len(fn(u, s, 10)) < 10 for u, s in seen.items())
        overlap = len(set(rank[:10]) & set(base_rank[:10]))
        print(f"E6 {n:2d} tháng: {len(w)} rating, {int((w.rating >= POSITIVE).sum())} lượt thích, "
              f"{w[w.rating >= POSITIVE].movieId.nunique()} phim được thích | "
              f"recall {r['recall@k']} ndcg {r['ndcg@k']} mrr {r['mrr@k']} map {r['map@k']} | "
              f"top10 trùng baseline {overlap}/10, user nhận < 10 phim: {short}")

    b = res_base["recalls"]
    for n in MONTHS:
        w = results[n]["recalls"]
        print(f"E6 {n:2d} tháng vs baseline theo user (Recall): hơn {sum(x > y for x, y in zip(w, b))},"
              f" bằng {sum(x == y for x, y in zip(w, b))}, kém {sum(x < y for x, y in zip(w, b))} / {len(b)}")

    for n in [6, 24]:
        _, rank = popularity_from(window_filter(train, n))
        print(f"E6 top 5 ở khung {n} tháng: " + "; ".join(titles[m][:30] for m in rank[:5]))
    print("E6 top 5 baseline: " + "; ".join(titles[m][:30] for m in base_rank[:5]))

    plot_metric_by_param(
        results,
        xlabel="khung thời gian cuối train (tháng)",
        baseline={"popularity toàn bộ train": res_base},
        title="Popularity chỉ đếm lượt thích trong khung thời gian",
        filename="e6_window_by_months.png",
    )
