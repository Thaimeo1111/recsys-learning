"""Ngày 15: ma trận thưa user × phim cho ALS; kích thước và độ thưa.

Chạy: .venv/bin/python mvp2_matrix.py
1. Ví dụ tay (3 user, 4 phim) cho ba chế độ của mf.Interactions.
2. Kích thước, số ô khác 0, độ thưa [L8 tr.27], bộ nhớ CSR so với ma trận dày; cho toàn bộ dữ liệu
   (phải khớp 0.9830 của Giai đoạn 0) và train của time_split, per_user_time_split.
3. Phân bố số tương tác mỗi user, mỗi phim; user có hàng rỗng ở chế độ "thích";
   phần test nằm ngoài ma trận (user hoặc phim không có trong train: ALS không có vector cho họ) [L2 tr.25].
"""
import numpy as np
import pandas as pd
from common import load, time_split, per_user_time_split, POSITIVE
from mf import Interactions, MODES

# ---------- 1. Ví dụ tay ----------
toy = pd.DataFrame({"userId": [10, 10, 20, 20, 20, 30], "movieId": [1, 3, 1, 2, 4, 2],
                    "rating": [5.0, 2.0, 4.0, 3.5, 4.5, 1.0]})
want = {"thích": [[1, 0, 0, 0], [1, 0, 0, 1], [0, 0, 0, 0]],
        "mọi rating": [[1, 0, 1, 0], [1, 1, 0, 1], [0, 1, 0, 0]],
        "rating": [[5, 0, 2, 0], [4, 3.5, 0, 4.5], [0, 1, 0, 0]]}
for mode in MODES:
    it = Interactions(toy, mode)
    assert np.array_equal(it.X.toarray(), np.array(want[mode], dtype=np.float32)), mode
print("E17 ví dụ tay: 3 user × 4 phim, ba chế độ khớp ma trận viết tay"
      " (user 30 chỉ chấm 1 phim 1.0 sao: hàng rỗng ở chế độ 'thích')")

# ---------- 2. Kích thước và độ thưa ----------
ratings, movies = load()
tr, te = time_split(ratings)
tr9, te9 = per_user_time_split(ratings)
full = Interactions(ratings, "mọi rating")
assert abs(full.sparsity - (1 - 100836 / (9724 * 610))) < 1e-12
print(f"\nE17 toàn bộ dữ liệu, 'mọi rating': {full.shape[0]} × {full.shape[1]}, {full.X.nnz} ô khác 0,"
      f" độ thưa {full.sparsity:.4f} (khớp Giai đoạn 0)")

rows = []
for split, d in [("toàn bộ", ratings), ("time_split train", tr), ("per_user train", tr9)]:
    for mode in MODES:
        it = Interactions(d, mode)
        csr, dense = it.nbytes()
        per_u = np.diff(it.X.indptr)
        per_i = np.bincount(it.X.indices, minlength=it.shape[1])
        rows.append({"dữ liệu": split, "chế độ": mode, "user": it.shape[0], "phim": it.shape[1],
                     "ô khác 0": it.X.nnz, "độ thưa": it.sparsity,
                     "TV/user": np.median(per_u), "TV/phim": np.median(per_i),
                     "user hàng rỗng": int((per_u == 0).sum()), "phim cột rỗng": int((per_i == 0).sum()),
                     "CSR KB": csr / 1024, "dày KB": dense / 1024})
tab = pd.DataFrame(rows)
print("\nE17 ma trận theo dữ liệu và chế độ (TV = trung vị số tương tác):")
print(tab.to_string(index=False, float_format=lambda x: f"{x:.4f}" if x < 1 else f"{x:.0f}"))

# ---------- 3. Phần test nằm ngoài ma trận ----------
print("\nE17 phần test ALS không với tới (không có hàng hoặc cột trong ma trận train) [L2 tr.25]:")
for split, a, b in [("time_split", tr, te), ("per_user", tr9, te9)]:
    it = Interactions(a, "thích")
    liked = b[b.rating >= POSITIVE]
    cold_u = ~liked.userId.isin(it.uidx)
    cold_i = ~liked.movieId.isin(it.iidx)
    print(f"   {split:10s}: {len(liked)} lượt thích trong test; user không có trong train"
          f" {cold_u.mean():.1%} ({liked[cold_u].userId.nunique()} user); phim không có trong train"
          f" {cold_i.mean():.1%}; còn lại ALS có thể chấm {(~cold_u & ~cold_i).mean():.1%}")
