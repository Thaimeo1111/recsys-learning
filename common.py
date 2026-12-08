import numpy as np
import pandas as pd

POSITIVE = 4.0  # rating >= 4 được coi là "thích"

def load(path="ml-latest-small/"):
 return pd.read_csv(path + "ratings.csv"), pd.read_csv(path + "movies.csv")

def time_split(ratings, test_frac=0.2):
 """Chia theo thời gian: train là quá khứ, test là tương lai."""
 cutoff = ratings.timestamp.quantile(1 - test_frac)
 return ratings[ratings.timestamp < cutoff], ratings[ratings.timestamp >= cutoff]

def random_split(ratings, test_frac=0.2, seed=42):
 """Chia ngẫu nhiên từng dòng rating (không theo thời gian), chỉ để so với time_split."""
 test = ratings.sample(frac=test_frac, random_state=seed)
 return ratings.drop(test.index), test

def rank_metrics(hits, n_relevant, k):
 """Độ đo cho MỘT user. hits: list 0/1 theo thứ tự gợi ý; n_relevant = P_u.
 - recall: TP_u / min(P_u, K)                         [L8 tr.12]
 - ndcg  : DCG chia log2(i+1), i tính từ 1             [L8 tr.21]
           IDCG cộng min(P_u, K) vị trí đầu (slide cộng h = số hit, xem docs/ket-qua.md)
 - rr    : 1 / vị trí hit đầu tiên, 0 nếu không có hit [L8 tr.17]
 - ap    : trung bình precision tại mỗi hit, chia cho số hit, 0 nếu không có hit [L8 tr.24-25]
 """
 hits = list(hits)[:k]
 n_hit = sum(hits)
 recall = n_hit / min(n_relevant, k)
 dcg = sum(h / np.log2(i + 2) for i, h in enumerate(hits))
 idcg = sum(1 / np.log2(i + 2) for i in range(min(n_relevant, k)))
 rr = next((1 / (i + 1) for i, h in enumerate(hits) if h), 0.0)
 precs, found = [], 0
 for i, h in enumerate(hits):
  if h:
   found += 1
   precs.append(found / (i + 1))
 ap = sum(precs) / n_hit if n_hit else 0.0
 return {"recall": recall, "ndcg": dcg / idcg, "rr": rr, "ap": ap}

def rankscore(hits, n_relevant, alpha=2):
 """Rank score [L8 tr.19]: hit ở vị trí r được 2^(-(r-1)/alpha) (giảm theo cấp số nhân,
 alpha = "ranking half life"), chia cho mức tối đa khi |T| = n_relevant phim đứng đầu.
 Như slide, mẫu số cộng đến |T| (không cắt ở K)."""
 p = sum(2 ** (-i / alpha) for i, h in enumerate(hits) if h)
 pmax = sum(2 ** (-i / alpha) for i in range(n_relevant))
 return p / pmax

def liftindex(hits):
 """Liftindex [L8 tr.20]: chia danh sách thành 10 phần, hit ở phần 1 được 1, phần 2 được 0.9, ...,
 phần 10 được 0.1 (giảm tuyến tính); chia cho số hit, 0 nếu không có hit.
 Với danh sách n phim, phim ở vị trí r (từ 1) có trọng số 1 - (r-1)/n (n = 10: 1, 0.9, ..., 0.1;
 n = 5: 1, 0.8, ..., 0.2 như ví dụ L8 tr.22)."""
 hits = list(hits)
 n, n_hit = len(hits), sum(hits)
 return sum((1 - i / n) for i, h in enumerate(hits) if h) / n_hit if n_hit else 0.0

def evaluate(recommend_fn, train, test, k=10):
 """recommend_fn(user_id, seen_items:set, k) -> list[movieId]"""
 seen = train.groupby("userId").movieId.apply(set).to_dict()
 truth = (test[test.rating >= POSITIVE]
          .groupby("userId").movieId.apply(set).to_dict())
 recalls, ndcgs, rrs, aps, n_rel, users, skipped = [], [], [], [], [], [], 0
 for u, relevant in truth.items():
  if u not in seen:          # người dùng chưa có lịch sử: cold start
   skipped += 1
   continue
  recs = recommend_fn(u, seen[u], k)
  hits = [1 if m in relevant else 0 for m in recs]
  m = rank_metrics(hits, len(relevant), k)
  recalls.append(m["recall"])
  ndcgs.append(m["ndcg"])
  rrs.append(m["rr"])
  aps.append(m["ap"])
  n_rel.append(len(relevant))
  users.append(u)
 return {"recall@k": round(float(np.mean(recalls)), 4),
         "ndcg@k": round(float(np.mean(ndcgs)), 4),
         "mrr@k": round(float(np.mean(rrs)), 4),
         "map@k": round(float(np.mean(aps)), 4),
         "users_evaluated": len(recalls),
         "users_skipped_cold": skipped,
         "recalls" : recalls, "ndcgs" : ndcgs, "rrs" : rrs, "aps" : aps,
         "n_relevant" : n_rel, "users" : users}


HIST_BINS = [0, 50, 200, np.inf]
HIST_LABELS = ["< 50 phim", "50 đến 199", "≥ 200 phim"]

def by_history_group(res, train, bins=HIST_BINS, labels=HIST_LABELS):
 """Kết quả evaluate() theo nhóm độ dài lịch sử user (số phim đã chấm trong train).
 Trả bảng: số user, Recall, NDCG TB, tỉ lệ user Recall = 0, TB số phim thích trong test."""
 hist = train.groupby("userId").size()
 df = pd.DataFrame({"user": res["users"], "recall": res["recalls"], "ndcg": res["ndcgs"],
                    "n_rel": res["n_relevant"]})
 df["hist"] = hist.loc[df.user].to_numpy()
 df["group"] = pd.cut(df["hist"], bins, labels=labels, right=False)
 g = df.groupby("group", observed=False)
 return pd.DataFrame({"users": g.size(), "recall": g.recall.mean(), "ndcg": g.ndcg.mean(),
                      "hit0": g.recall.apply(lambda x: (x == 0).mean()),
                      "n_rel": g.n_rel.mean()})

def cluster_bootstrap(df, value="value", cluster="user", n_boot=2000, seed=0):
 """Trung bình của cột `value` và khoảng tin cậy 95% bằng bootstrap theo cụm (ngoài slides).
 Lấy mẫu lại các user (có hoàn lại), giữ mọi dòng của user đó, vì một user có thể
 xuất hiện nhiều lần (nhiều mốc) và các dòng của cùng user không độc lập."""
 rng = np.random.default_rng(seed)
 g = df.groupby(cluster)[value].agg(["sum", "count"])
 s, c = g["sum"].to_numpy(), g["count"].to_numpy()
 idx = rng.integers(0, len(g), size=(n_boot, len(g)))
 boots = s[idx].sum(axis=1) / c[idx].sum(axis=1)
 return float(s.sum() / c.sum()), float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))

def per_user_time_split(ratings, test_frac=0.2):
 """Chia theo thời gian riêng từng user: 20% rating cuối (làm tròn, ít nhất 1) của mỗi user vào test."""
 r = ratings.sort_values(["userId", "timestamp"], kind="stable")
 pos = r.groupby("userId").cumcount()
 n = r.groupby("userId").userId.transform("size")
 n_test = np.maximum(1, np.round(n * test_frac)).astype(int)
 is_test = pos >= n - n_test
 return r[~is_test], r[is_test]

def rolling_windows(ratings, qs=(0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9), step=0.1):
 """Các cặp (nhãn, train, test) không chồng nhau như E8: test = [q, q + step) theo phân vị thời gian."""
 ts = ratings.timestamp
 out = []
 for q in qs:
  lo = ts.quantile(q)
  if q + step < 1.0 - 1e-9:
   test = ratings[(ts >= lo) & (ts < ts.quantile(q + step))]
  else:
   test = ratings[ts >= lo]
  out.append((f"{q:.0%}", ratings[ts < lo], test))
 return out

def evaluate_fixed_relevant(recommend_fn, train, test, n_rel, seeds=(0, 1, 2, 3, 4), k=10):
 """Như evaluate() nhưng mỗi user chỉ giữ đúng n_rel phim thích (lấy ngẫu nhiên) làm đáp án,
 để so nhóm user mà không bị lẫn với số phim thích trong test (P_u). Bỏ user có < n_rel phim thích.
 Trả DataFrame: user, recall, ndcg (TB qua các seed lấy mẫu), p_u (số phim thích thật)."""
 seen = train.groupby("userId").movieId.apply(set).to_dict()
 truth = (test[test.rating >= POSITIVE].groupby("userId").movieId.apply(sorted).to_dict())
 rows = []
 for u, rel in truth.items():
  if u not in seen or len(rel) < n_rel:
   continue
  recs = recommend_fn(u, seen[u], k)
  rec_l, ndcg_l = [], []
  for s in seeds:
   sub = set(np.random.default_rng([s, int(u)]).choice(rel, n_rel, replace=False).tolist())
   m = rank_metrics([1 if x in sub else 0 for x in recs], n_rel, k)
   rec_l.append(m["recall"])
   ndcg_l.append(m["ndcg"])
  rows.append({"user": u, "recall": np.mean(rec_l), "ndcg": np.mean(ndcg_l), "p_u": len(rel)})
 return pd.DataFrame(rows, columns=["user", "recall", "ndcg", "p_u"])
