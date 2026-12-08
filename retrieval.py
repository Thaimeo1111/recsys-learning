"""Giai đoạn 3, tầng retrieval: lấy K ứng viên mỗi user bằng tích vô hướng x_uᵀy_i trên vector item ALS,
dùng `faiss` (ngoài slides). Thiết kế hai tầng = lai kiểu đường ống, thác nước [L7 tr.16 đến 19]: tầng sau
chỉ xếp lại ứng viên của tầng trước.

Ba loại index (đều theo tích vô hướng):
  "flat": tìm chính xác (so với mọi item);
  "hnsw": đồ thị HNSW, gần đúng (M = 32, efSearch = 128);
  "ivf":  chia item thành nlist cụm theo k-means, chỉ tìm trong nprobe cụm gần nhất, gần đúng.
Bỏ phim đã xem: tìm K + |seen| rồi bỏ phim đã xem, nên luôn trả đúng K phim (nếu đủ phim).
"""
import numpy as np


class ItemIndex:
    def __init__(self, Y, item_ids, kind="flat", hnsw_m=32, ef_search=128, nlist=64, nprobe=8):
        import faiss
        self.Y = np.ascontiguousarray(Y, dtype=np.float32)
        self.item_ids = np.asarray(item_ids)
        self.pos = {m: j for j, m in enumerate(self.item_ids)}
        d = self.Y.shape[1]
        if kind == "flat":
            self.index = faiss.IndexFlatIP(d)
        elif kind == "hnsw":
            self.index = faiss.IndexHNSWFlat(d, hnsw_m, faiss.METRIC_INNER_PRODUCT)
            self.index.hnsw.efSearch = ef_search
        elif kind == "ivf":
            q = faiss.IndexFlatIP(d)
            self.index = faiss.IndexIVFFlat(q, d, min(nlist, len(self.Y) // 39 or 1), faiss.METRIC_INNER_PRODUCT)
            self.index.train(self.Y)
            self.index.nprobe = nprobe
            self._quantizer = q                               # giữ tham chiếu để không bị giải phóng
        else:
            raise ValueError(kind)
        self.index.add(self.Y)
        self.kind = kind

    def search(self, x, seen=(), k=200):
        """Top-k movieId theo x·y_i, bỏ phim trong seen. Trả list movieId (đúng k nếu đủ phim)."""
        seen_idx = {self.pos[m] for m in seen if m in self.pos}
        kk = min(len(self.Y), k + len(seen_idx))
        _, I = self.index.search(np.asarray(x, dtype=np.float32)[None, :], kk)
        out = [int(self.item_ids[j]) for j in I[0] if j >= 0 and j not in seen_idx]
        return out[:k]


def exact_top(Y, item_ids, x, seen=(), k=200):
    """Đối chiếu bằng numpy: tính điểm mọi item, bỏ phim đã xem, lấy k lớn nhất."""
    s = np.asarray(Y, dtype=np.float64) @ np.asarray(x, dtype=np.float64)
    pos = {m: j for j, m in enumerate(item_ids)}
    s[[pos[m] for m in seen if m in pos]] = -np.inf
    top = np.argsort(-s, kind="stable")[:k]
    return [int(item_ids[j]) for j in top if np.isfinite(s[j])]
