"""Giai đoạn 4: re-ranking đa dạng bằng MMR và các chỉ số đa dạng (ngoài slides).

Nguồn học: Carbonell và Goldstein (1998), "The Use of MMR, Diversity-Based Reranking for Reordering Documents and
Producing Summaries"; Ziegler et al. (2005), "Improving Recommendation Lists Through Topic Diversification" (ILS).

MMR: chọn lần lượt k phim; mỗi bước lấy i ∉ S lớn nhất theo
    λ·rel(i) − (1 − λ)·max_{j ∈ S} sim(i, j)
  rel ∈ [0, 1] (điểm tầng ranking đã chuẩn hóa), sim = cosine giữa vector phim. λ = 1: giữ nguyên thứ tự.
ILS (intra-list similarity): TB cosine giữa mọi cặp phim trong danh sách; càng thấp càng đa dạng.
"""
import numpy as np


def unit_rows(V):
    V = np.asarray(V, dtype=np.float64)
    n = np.linalg.norm(V, axis=1, keepdims=True)
    return np.divide(V, n, out=np.zeros_like(V), where=n > 0)


def mmr(rel, V, lam, k=10):
    """rel: (n,) độ liên quan; V: (n, d) vector đã chuẩn hóa. Trả chỉ số theo thứ tự chọn."""
    n = len(rel)
    if n == 0:
        return []
    k = min(k, n)
    chosen = [int(np.argmax(rel))]                  # bước đầu: chỉ có rel (max sim với tập rỗng = 0)
    max_sim = V @ V[chosen[0]]
    avail = np.ones(n, bool)
    avail[chosen[0]] = False
    while len(chosen) < k:
        score = lam * rel - (1 - lam) * max_sim
        score[~avail] = -np.inf
        j = int(np.argmax(score))
        chosen.append(j)
        avail[j] = False
        max_sim = np.maximum(max_sim, V @ V[j])
    return chosen


def ils(V):
    """V: vector đã chuẩn hóa của các phim trong danh sách."""
    k = len(V)
    if k < 2:
        return np.nan
    G = V @ V.T
    return float((G.sum() - np.trace(G)) / (k * (k - 1)))
