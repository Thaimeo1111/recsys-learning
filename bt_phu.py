"""Ngày 9: số liệu cho các bài tập phụ trong docs/Q.txt.

Chạy: MPLBACKEND=Agg .venv/bin/python bt_phu.py
1. % phim trong truth (test, rating >= 4) không nằm trong all_items (phim của train).
2. Ước lượng M/N cho random so với Recall thực tế của random.
3. Macro average (trung bình đều theo user) so với micro average (gộp mọi user).
"""
import numpy as np
from common import load, time_split, evaluate, rank_metrics, rankscore, liftindex, POSITIVE
from baselines import popularity_ranking, make_recommender, make_random

ratings, _ = load()
train, test = time_split(ratings)
all_items = set(train.movieId)
truth_df = test[test.rating >= POSITIVE]

# --- 1. Cold start phía phim ---
pairs_out = (~truth_df.movieId.isin(all_items)).mean()
movies_out = 1 - len(set(truth_df.movieId) & all_items) / truth_df.movieId.nunique()
seen = train.groupby("userId").movieId.apply(set).to_dict()
eval_df = truth_df[truth_df.userId.isin(seen)]
pairs_out_eval = (~eval_df.movieId.isin(all_items)).mean()
print(f"BT1 truth: {len(truth_df)} cặp (user, phim thích), {truth_df.movieId.nunique()} phim khác nhau")
print(f"BT1 không có trong all_items: {pairs_out:.1%} số cặp, {movies_out:.1%} số phim khác nhau;"
      f" riêng 28 user được chấm: {pairs_out_eval:.1%} số cặp")

# Trần Recall: nếu gợi ý hoàn hảo nhưng chỉ chọn từ all_items
truth = eval_df.groupby("userId").movieId.apply(set)
ceil = [min(len(rel & all_items), 10) / min(len(rel), 10) for rel in truth]
print(f"BT1 trần Recall@10 khi chỉ gợi ý phim trong train (TB 28 user): {np.mean(ceil):.4f}")

# --- 2. M/N cho random ---
# N = số phim ứng viên chưa xem; M = số phim thích trong test nằm trong ứng viên.
# Kỳ vọng số hit trong k phim = k·M/N  ->  Recall kỳ vọng = k·M/N / min(P_u, k)
exp_recall, Ms, Ns = [], [], []
for u, rel in truth.items():
    cands = all_items - seen[u]
    M, N = len(rel & cands), len(cands)
    Ms.append(M)
    Ns.append(N)
    exp_recall.append(10 * M / N / min(len(rel), 10))
print(f"BT2 TB N = {np.mean(Ns):.0f} phim ứng viên, TB M = {np.mean(Ms):.1f} phim thích trong ứng viên,"
      f" TB M/N = {np.mean(np.array(Ms) / np.array(Ns)):.5f}")
runs = []
for sd in range(20):
    runs.append(evaluate(make_random(train, sd), train, test)["recall@k"])
print(f"BT2 Recall@10 kỳ vọng theo M/N = {np.mean(exp_recall):.4f};"
      f" thực tế random 20 seed (0..19) = {np.mean(runs):.4f} ± {np.std(runs):.4f}")

# --- 3. Macro so với micro average ---
pop_fn = make_recommender(popularity_ranking(train))
res = evaluate(pop_fn, train, test)
hits = [r * min(n, 10) for r, n in zip(res["recalls"], res["n_relevant"])]
micro = sum(hits) / sum(min(n, 10) for n in res["n_relevant"])
small = [r for r, n in zip(res["recalls"], res["n_relevant"]) if n < 10]
large = [r for r, n in zip(res["recalls"], res["n_relevant"]) if n >= 10]
print(f"BT3 popularity Recall@10: macro {res['recall@k']:.4f}, micro {micro:.4f}")
print(f"BT3 user có < 10 phim thích trong test: {len(small)} user, Recall TB {np.mean(small):.4f},"
      f" giá trị khác nhau {sorted(set(round(x, 3) for x in small))}")
print(f"BT3 user có >= 10 phim thích trong test: {len(large)} user, Recall TB {np.mean(large):.4f}")

# --- 4. Kiểm tra lại bài NDCG tính tay ---
print(f"BT4 NDCG [1,0,0,0,0] = {rank_metrics([1,0,0,0,0], 1, 5)['ndcg']:.4f},"
      f" [0,0,0,0,1] = {rank_metrics([0,0,0,0,1], 1, 5)['ndcg']:.4f}")

# --- 5. Ví dụ L8 tr.22 đến 23: hits [0,1,1,1,0], |T| = 3 ---
# Tính tay (slide): alpha = 2: rankscore_p = 2^(-1/2) + 2^(-2/2) + 2^(-3/2) = 1.56,
#   rankscore_max = 2^0 + 2^(-1/2) + 2^(-2/2) = 2.21, rankscore = 1.56 / 2.21 ≈ 0.71
# alpha = 1: 0.875 / 1.75 = 0.5;  liftindex = (0.8 + 0.6 + 0.4) / 3 = 0.6;  nDCG ≈ 0.73
ex = [0, 1, 1, 1, 0]
print(f"BT5 L8 tr.22-23, hits {ex}, |T| = 3: rankscore alpha=2 {rankscore(ex, 3, 2):.4f} (slide ≈ 0.71),"
      f" alpha=1 {rankscore(ex, 3, 1):.4f} (slide 0.5), liftindex {liftindex(ex):.4f} (slide 0.6),"
      f" nDCG {rank_metrics(ex, 3, 5)['ndcg']:.4f} (slide ≈ 0.73)")
# Hai bài NDCG ở trên, đo thêm bằng rankscore và liftindex (danh sách 5 phim, 1 phim liên quan)
for h in ([1, 0, 0, 0, 0], [0, 0, 0, 0, 1]):
    print(f"BT5 hits {h}: rankscore alpha=2 {rankscore(h, 1, 2):.4f}, liftindex {liftindex(h):.4f},"
          f" nDCG {rank_metrics(h, 1, 5)['ndcg']:.4f}")
