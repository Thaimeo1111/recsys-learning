"""Giai đoạn 4: khám phá bằng bandit trên log (ngoài slides).

Nguồn học: Sutton và Barto, "Reinforcement Learning: An Introduction" (2018), chương 2 (ε-greedy, UCB);
Chapelle và Li (2011), "An Empirical Evaluation of Thompson Sampling"; Li et al. (2010), "A Contextual-Bandit
Approach to Personalized News Article Recommendation" (đánh giá bandit trên log).

Mô hình: mỗi phim là một "cánh tay" (arm) với xác suất được thích θ_i chưa biết; niềm tin về θ_i là Beta(a_i, b_i).
  Tiên nghiệm: a_i = A0 + α_i·p_i, b_i = A0 + α_i·(1 − p_i), tức kỳ vọng ≈ p_i và "độ chắc" ≈ α_i lượt quan sát;
  p_i = tỉ lệ user (đã hoạt động) thích phim i; phim chưa có rating: p_i = TB p của các phim đã biết.
  α_i = ALPHA_KNOWN nếu phim đã có rating, ALPHA_NEW nếu chưa (biết rất ít). A0 nhỏ chỉ để a, b > 0.
  (Bản đầu dùng a = 1 + α·p: phần "+1" làm phim chưa ai chấm có kỳ vọng 1/4, cao hơn gần mọi phim đã biết,
  nên cả greedy cũng "khám phá" ngoài ý muốn. Đã sửa.)
  Sau mỗi lượt gợi ý: phim được thích thì a_i += 1, không thì b_i += 1 (phản hồi chỉ cho phim đã gợi ý).
Chính sách chọn 10 phim (chưa xem, có trong catalog):
  greedy        : 10 phim có E[θ] = a/(a+b) lớn nhất;
  ε-greedy      : mỗi ô, xác suất ε lấy một phim ngẫu nhiên đều trong catalog, ngược lại lấy phim greedy kế tiếp;
  UCB (Bayes)   : E[θ] + c·SD[θ] (c = 2, chọn trước), ưu tiên phim chưa chắc chắn;
  Thompson      : rút θ̃_i ~ Beta(a_i, b_i) rồi lấy 10 phim có θ̃ lớn nhất.
"""
import numpy as np

ALPHA_KNOWN, ALPHA_NEW, UCB_C, A0 = 50.0, 2.0, 2.0, 0.01


def beta_prior(p, known):
    p = np.asarray(p, dtype=float).copy()
    p_new = p[known].mean() if known.any() else 0.0
    p[~known] = p_new
    alpha = np.where(known, ALPHA_KNOWN, ALPHA_NEW)
    return A0 + alpha * p, A0 + alpha * (1.0 - p)


def choose(policy, a, b, allowed, rng, k=10, eps=0.0):
    """Trả chỉ số 10 phim. allowed: mảng bool (trong catalog và chưa xem)."""
    idx = np.flatnonzero(allowed)
    if len(idx) == 0:
        return np.array([], dtype=int)
    aa, bb = a[idx], b[idx]
    mean = aa / (aa + bb)
    if policy == "thompson":
        score = rng.beta(aa, bb)
    elif policy == "ucb":
        sd = np.sqrt(aa * bb / ((aa + bb) ** 2 * (aa + bb + 1)))
        score = mean + UCB_C * sd
    else:
        score = mean
    order = idx[np.lexsort((idx, -score))]
    if policy != "egreedy" or eps == 0:
        return order[:k]
    out, used, gi = [], set(), 0
    for _ in range(min(k, len(idx))):
        if rng.random() < eps:
            while True:
                j = int(rng.choice(idx))
                if j not in used:
                    break
        else:
            while order[gi] in used:
                gi += 1
            j = int(order[gi])
        used.add(j)
        out.append(j)
    return np.array(out, dtype=int)
