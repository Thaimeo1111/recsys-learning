"""Giai đoạn 2: phân rã ma trận [L2 tr.31 đến 33], WMF / ALS [L3 tr.40 đến 41] (thư viện `implicit`, ngoài slides).

Ngày 15: ma trận thưa user × phim (scipy.sparse.csr_matrix) từ train.
Ba cách đổi rating thành tương tác ẩn (WMF cần dữ liệu tiềm ẩn r_ui >= 0, p_ui = 1 nếu r_ui > 0 [L3 tr.41]):
  "thích":     r_ui = 1 nếu rating >= POSITIVE (4), không ghi gì nếu < 4 (phim xem mà không thích coi như chưa xem);
  "mọi rating": r_ui = 1 cho mọi phim đã chấm (đã xem = tương tác, kể cả không thích);
  "rating":    r_ui = rating (0.5 đến 5) cho mọi phim đã chấm; dùng làm độ tin cậy c_ui = 1 + α·r_ui.
Chỉ số hàng / cột lấy theo MỌI user và MỌI phim có trong train (kể cả user không thích phim nào ở chế độ
"thích": hàng của họ rỗng), để cùng một train luôn cho cùng một chỉ số.
"""
import numpy as np
import scipy.sparse as sp
from common import POSITIVE

MODES = ("thích", "mọi rating", "rating")


class Interactions:
    def __init__(self, train, mode="thích"):
        assert mode in MODES, mode
        self.mode = mode
        self.users = np.sort(train.userId.unique())
        self.items = np.sort(train.movieId.unique())
        self.uidx = {u: i for i, u in enumerate(self.users)}
        self.iidx = {m: j for j, m in enumerate(self.items)}
        d = train[train.rating >= POSITIVE] if mode == "thích" else train
        rows = np.searchsorted(self.users, d.userId.to_numpy())
        cols = np.searchsorted(self.items, d.movieId.to_numpy())
        vals = d.rating.to_numpy(np.float32) if mode == "rating" else np.ones(len(d), np.float32)
        self.X = sp.csr_matrix((vals, (rows, cols)), shape=(len(self.users), len(self.items)), dtype=np.float32)
        self.X.sum_duplicates()
        assert self.X.nnz == len(d), "mỗi (user, phim) chỉ có một rating"

    @property
    def shape(self):
        return self.X.shape

    @property
    def sparsity(self):
        """1 − |R| / (|U|·|I|) [L8 tr.27]."""
        return 1.0 - self.X.nnz / (self.shape[0] * self.shape[1])

    def nbytes(self):
        """Bộ nhớ của CSR (data + indices + indptr) so với ma trận dày float32."""
        csr = self.X.data.nbytes + self.X.indices.nbytes + self.X.indptr.nbytes
        return csr, self.shape[0] * self.shape[1] * 4

    def row(self, u):
        """Hàng của user u (csr 1 × N); hàng rỗng nếu u không có trong train."""
        i = self.uidx.get(u)
        return self.X[i] if i is not None else sp.csr_matrix((1, self.shape[1]), dtype=np.float32)


# ---------------------------------------------------------------------------
# Ngày 16: ALS cho WMF [L3 tr.41] bằng `implicit` (ngoài slides)
# ---------------------------------------------------------------------------

def confidence_matrix(inter, alpha):
    """C với c_ui = 1 + α·r_ui ở ô có tương tác [L3 tr.41]. `implicit` coi giá trị lưu trong ma trận là
    c_ui (ô trống: c = 1, p = 0), nên truyền thẳng C và đặt alpha = 1 trong thư viện."""
    C = inter.X.copy()
    C.data = 1.0 + alpha * C.data
    return C


def fold_in(Y, item_idx, conf, reg):
    """Vector user theo công thức nghiệm của slide [L3 tr.41], giữ Y cố định:
    x_u = (YᵀCᵘY + λI)⁻¹ YᵀCᵘ p(u), với Cᵘ = diag(c_ui) (ô trống c = 1), p_ui = 1 ở ô có tương tác.
    Viết gọn: YᵀCᵘY = YᵀY + Σ_{i có tương tác} (c_ui − 1)·y_i y_iᵀ; YᵀCᵘp(u) = Σ_{i có tương tác} c_ui·y_i."""
    Y = np.asarray(Y, dtype=np.float64)
    f = Y.shape[1]
    A = Y.T @ Y + reg * np.eye(f)
    if len(item_idx) == 0:
        return np.zeros(f)
    Yi = Y[item_idx]
    c = np.asarray(conf, dtype=np.float64)
    A += (Yi * (c - 1.0)[:, None]).T @ Yi
    b = (Yi * c[:, None]).sum(0)
    return np.linalg.solve(A, b)


class ALSRecommender:
    """Huấn luyện ALS trên Interactions(mode); gợi ý bằng fold_in cho user bất kỳ có lịch sử (kể cả user
    không có trong ma trận huấn luyện), lọc phim đã xem. history: dict u -> (movieIds, ratings).
    Mặc định chọn trước khi chạy: factors 32, λ = 0.1, 15 vòng; α = 40 cho tương tác nhị phân (Hu et al. 2008
    dùng 40), α = 8 cho chế độ "rating" (để rating 5 cũng có c = 41)."""

    def __init__(self, inter, history, factors=32, reg=0.1, alpha=None, iterations=15, seed=0, fallback=None):
        from implicit.als import AlternatingLeastSquares
        self.inter, self.history, self.reg, self.fallback = inter, history, reg, fallback
        self.alpha = alpha if alpha is not None else (8.0 if inter.mode == "rating" else 40.0)
        self.model = AlternatingLeastSquares(factors=factors, regularization=reg, alpha=1.0,
                                             iterations=iterations, random_state=seed,
                                             calculate_training_loss=False)
        self.model.fit(confidence_matrix(inter, self.alpha), show_progress=False)
        self.Y = np.asarray(self.model.item_factors, dtype=np.float64)
        self.n_fallback = 0

    def user_vector(self, u):
        mids, rr = self.history.get(u, ((), ()))
        idx, conf = [], []
        for m, r in zip(mids, rr):
            j = self.inter.iidx.get(m)
            if j is None or (self.inter.mode == "thích" and r < POSITIVE):
                continue
            idx.append(j)
            conf.append(1.0 + self.alpha * (r if self.inter.mode == "rating" else 1.0))
        return fold_in(self.Y, np.array(idx, dtype=int), conf, self.reg), len(idx)

    def scores(self, u):
        x, n = self.user_vector(u)
        return (self.Y @ x if n else None)

    def __call__(self, u, seen, k):
        s = self.scores(u)
        if s is None:
            self.n_fallback += 1
            fb = self.fallback(u) if callable(self.fallback) else (self.fallback or [])
            return [m for m in fb if m not in seen][:k]
        s = s.copy()
        seen_idx = [self.inter.iidx[m] for m in seen if m in self.inter.iidx]
        s[seen_idx] = -np.inf
        top = np.argsort(-s, kind="stable")[:k]
        return [int(self.inter.items[j]) for j in top if np.isfinite(s[j])]


def history_of(train):
    return {u: (g.movieId.to_numpy(), g.rating.to_numpy(np.float64)) for u, g in train.groupby("userId")}


class BPRRecommender:
    """BPR [L3 tr.42 đến 47] bằng `implicit` (ngoài slides): học thứ tự cặp i >_u j bằng SGD trên
    ln σ(x_uᵀy_i − x_uᵀy_j) − λ‖Θ‖². Thư viện thêm một cột hệ số chệch cho item (factors + 1).
    Khác ALS: không có nghiệm đóng để fold-in user mới, nên chỉ gợi ý được cho user có hàng trong ma trận
    huấn luyện; user có hàng rỗng (không phim thích nào) dùng fallback.
    Mặc định chọn trước khi chạy: learning_rate 0.01, λ 0.01, 100 vòng (mặc định của thư viện).
    num_threads = 1: SGD nhiều luồng của thư viện cập nhật không khóa nên chạy lại ra số khác; một luồng thì tái lập được."""

    def __init__(self, inter, factors=32, seed=0, fallback=None, learning_rate=0.01, reg=0.01, iterations=100):
        from implicit.bpr import BayesianPersonalizedRanking
        self.inter, self.fallback = inter, fallback
        self.model = BayesianPersonalizedRanking(factors=factors, learning_rate=learning_rate,
                                                 regularization=reg, iterations=iterations, random_state=seed,
                                                 num_threads=1)
        self.model.fit(inter.X, show_progress=False)
        self.U = np.asarray(self.model.user_factors, dtype=np.float64)
        self.V = np.asarray(self.model.item_factors, dtype=np.float64)
        self.has_row = np.diff(inter.X.indptr) > 0
        self.n_fallback = 0

    def __call__(self, u, seen, k):
        i = self.inter.uidx.get(u)
        if i is None or not self.has_row[i]:
            self.n_fallback += 1
            fb = self.fallback(u) if callable(self.fallback) else (self.fallback or [])
            return [m for m in fb if m not in seen][:k]
        s = self.V @ self.U[i]
        s[[self.inter.iidx[m] for m in seen if m in self.inter.iidx]] = -np.inf
        top = np.argsort(-s, kind="stable")[:k]
        return [int(self.inter.items[j]) for j in top if np.isfinite(s[j])]
