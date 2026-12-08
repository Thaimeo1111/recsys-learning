import numpy as np
from common import load, time_split, evaluate, POSITIVE
from plot import plot_distribution,plot_metric_by_param
from baselines import (popularity_ranking, movie_stats, mean_ranking, bayes_ranking,
                       bayes_scores, make_recommender, make_random)
ratings, movies = load()
train, test = time_split(ratings)

# --- Hệ thống 1: phổ biến nhất (đếm lượt thích) ---
ranked_by_count = popularity_ranking(train)
#E2 (logic xếp hạng ở baselines.py: mean_ranking, bayes_ranking)
stats = movie_stats(train)

def make_ranking(min_count):
 return mean_ranking(train, min_count, stats)

results = {}
for n in [1,5,10,20,50,100]:
 rec = make_recommender(make_ranking(n))
 results[n] = evaluate(rec,train,test)
 r = results[n]
 print("with n = ", n, r["recall@k"],r["ndcg@k"])

# E2: top 5 phim ở N = 1 và N = 5. Cột "thích_test" chỉ để chẩn đoán (đếm user trong test
# chấm >= 4), KHÔNG dùng để xếp hạng.
titles = movies.set_index("movieId").title
liked_test = test[test.rating >= POSITIVE].movieId.value_counts()
for n in [1, 5]:
 top = make_ranking(n)[:5]
 print(f"E2 top 5 ở N = {n} (số phim mean = 5.0: {(stats[stats['count'] >= n]['mean'] == 5).sum()}):")
 for mid in top:
  print(f"   {titles[mid][:40]:40s} mean {stats.loc[mid, 'mean']:.2f}"
        f"  count {stats.loc[mid, 'count']}  thích_test {liked_test.get(mid, 0)}")

# E2b: trung bình Bayes (ngoài slides). score = (v·R + m·C) / (v + m)
# v = số lượt chấm, R = rating trung bình của phim, C = rating trung bình toàn train.
# m = "số lượt chấm ảo" bằng C kéo phim ít lượt chấm về mức chung. m = 0 giống E2 với N = 1.
C = train.rating.mean()

M_VALUES = [0, 10, 50, 100, 200, 500]
results_bayes = {}
for mm in M_VALUES:
 results_bayes[mm] = evaluate(make_recommender(bayes_ranking(train, mm, stats)), train, test)
 r = results_bayes[mm]
 print(f"E2b m = {mm}: recall {r['recall@k']} ndcg {r['ndcg@k']} mrr {r['mrr@k']} map {r['map@k']}")
print(f"E2b C (rating trung bình train) = {C:.3f}")
print("E2b top 5 ở m = 100:")
scores100 = bayes_scores(train, 100, stats)
for mid in bayes_ranking(train, 100, stats)[:5]:
 v, R = stats.loc[mid, "count"], stats.loc[mid, "mean"]
 print(f"   {titles[mid][:40]:40s} mean {R:.2f}  count {v}  score {scores100[mid]:.3f}")

popularity = make_recommender(ranked_by_count)

res_pop = evaluate(popularity, train, test)

rand_runs = []

for seed in range(5):
 rand_runs.append(evaluate(make_random(train, seed),train,test))

def mean_std(runs,key):
 vals = [r[key] for r in runs]
 return np.mean(vals), np.std(vals)

r_m,r_s = mean_std(rand_runs,"recall@k")
n_m,n_s = mean_std(rand_runs,"ndcg@k")

print("E1 popularity: recall", res_pop["recall@k"], "ndcg", res_pop["ndcg@k"],
      "| users", res_pop["users_evaluated"], "skipped", res_pop["users_skipped_cold"])
print(f"E1 random 5 seed: recall {r_m:.4f} ± {r_s:.4f}, ndcg {n_m:.4f} ± {n_s:.4f}")
print(f"E1 popularity / random: recall x{res_pop['recall@k']/r_m:.1f}, ndcg x{res_pop['ndcg@k']/n_m:.1f}")
# MRR [L8 tr.17], MAP [L8 tr.24-25]
m_m,m_s = mean_std(rand_runs,"mrr@k")
a_m,a_s = mean_std(rand_runs,"map@k")
print("E1 popularity: mrr", res_pop["mrr@k"], "map", res_pop["map@k"])
print(f"E1 random 5 seed: mrr {m_m:.4f} ± {m_s:.4f}, map {a_m:.4f} ± {a_s:.4f}")

# E3: bỏ lọc `not in seen` cho popularity và Bayes m = 100, rồi kiểm tra mặc định vẫn lọc
pop_no_filter = make_recommender(ranked_by_count, filter_seen=False)

e3 = {
 "popularity": (res_pop, evaluate(pop_no_filter, train, test)),
 "bayes m=100": (results_bayes[100],
                 evaluate(make_recommender(bayes_ranking(train, 100, stats), filter_seen=False), train, test)),
}
for name, (on, off) in e3.items():
 print(f"E3 {name}: có lọc recall {on['recall@k']} ndcg {on['ndcg@k']}"
       f" | bỏ lọc recall {off['recall@k']} ndcg {off['ndcg@k']}"
       f" mrr {off['mrr@k']} map {off['map@k']}")

# Mỗi danh sách bỏ lọc có bao nhiêu phim user đã chấm trong train (chắc chắn trượt,
# vì không có cặp user-phim nào xuất hiện cả ở train và test)
seen_tr = train.groupby("userId").movieId.apply(set).to_dict()
truth_users = [u for u in test[test.rating >= POSITIVE].userId.unique() if u in seen_tr]
wasted = [sum(m in seen_tr[u] for m in pop_no_filter(u, seen_tr[u], 10)) for u in truth_users]
print(f"E3 popularity bỏ lọc: trung bình {np.mean(wasted):.1f}/10 phim đã xem trong top-10"
      f" (min {min(wasted)}, max {max(wasted)}, {len(wasted)} user)")

# Đặt lại: hàm mặc định phải cho đúng số E1 (có lọc)
assert evaluate(popularity, train, test)["recall@k"] == res_pop["recall@k"]
print("E3 kiểm tra: popularity mặc định vẫn lọc seen, Recall@10 =", res_pop["recall@k"])

# Độ thưa = 1 - |R| / (|I|·|U|)  [L8 tr.27], trên toàn bộ ratings
n_r, n_u, n_i = len(ratings), ratings.userId.nunique(), ratings.movieId.nunique()
print(f"Độ thưa: 1 - {n_r} / ({n_i} x {n_u}) = {1 - n_r / (n_i * n_u):.4f}")


plot_metric_by_param(
 results,
 xlabel="số lượt chấm tối thiểu N",
 baseline={"popularity (lượt thích)": res_pop},
 title="Xếp theo rating trung bình",
 filename= "e2_mean_rating_by_N.png"
)

# E2b: so từng user (cùng thứ tự user trong evaluate) Bayes m = 100 với popularity
b, p = results_bayes[100]["recalls"], res_pop["recalls"]
print(f"E2b m = 100 vs popularity theo user (Recall): hơn {sum(x > y for x, y in zip(b, p))},"
      f" bằng {sum(x == y for x, y in zip(b, p))}, kém {sum(x < y for x, y in zip(b, p))}"
      f" / {len(b)} user")

plot_metric_by_param(
 results_bayes,
 xlabel="hằng số m (số lượt chấm ảo)",
 baseline={"popularity (lượt thích)": res_pop},
 title="Trung bình Bayes (ngoài slides)",
 filename="e2b_bayes_by_m.png",
)

plot_distribution(
 {"random (seed 0)": rand_runs[0], "popularity": res_pop},
 title="E1",
 filename="e1_random_vs_pop.png",
)
