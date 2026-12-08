"""MVP 1: dữ liệu nội dung (thể loại + tag) cho gợi ý dựa trên nội dung.

Ngày 10: đọc và làm sạch tag theo [L4 tr.13] "Cải thiện không gian vector":
- chuẩn hóa chữ thường, bỏ dấu câu, gộp khoảng trắng  -> gộp biến thể chính tả
  ("thought-provoking" = "thought provoking")
- stemming nhẹ: bỏ "s" số nhiều ở cuối từ (ngoài slides về chi tiết: quy tắc tự viết,
  không dùng thư viện; slide chỉ nói "thay biến thể bằng từ gốc")
- xóa tag không thuộc lĩnh vực nội dung phim (NON_DOMAIN: tình trạng xem, nơi xem)
- giữ mỗi tag là một CỤM TỪ (không tách từ), theo ý "phát hiện cụm từ" của tr.13
- bỏ trùng: một user gắn cùng tag (sau chuẩn hóa) cho cùng phim chỉ tính một lần
- giảm kích thước: chỉ giữ n tag tiêu biểu nhất (top_n_vocab), thử hai giá trị n
Thể loại [L4 tr.6]: thuộc tính có cấu trúc; tag: mô tả tự do.
"""
import re
import numpy as np
import pandas as pd

GENRE_MISSING = "(no genres listed)"
# Tag không mô tả nội dung phim: trạng thái xem / nguồn xem / bảng xếp hạng ngoài
NON_DOMAIN = {
    "in netflix queue", "no dvd at netflix", "not available from netflix",
    "not seen", "seen at the cinema", "seen more than once", "imdb top 250",
}


def load_tags(path="ml-latest-small/"):
    return pd.read_csv(path + "tags.csv")


def _stem_word(w):
    return w[:-1] if len(w) > 4 and w.endswith("s") and not w.endswith(("ss", "us", "is", "ous")) else w


def normalize_tag(tag, stem=True):
    s = re.sub(r"[^a-z0-9 ]", " ", str(tag).lower())
    words = s.split()
    if stem:
        words = [_stem_word(w) for w in words]
    return " ".join(words)


def clean_tags(tags, stem=True, drop_non_domain=True, before=None):
    """Bảng tag đã làm sạch: userId, movieId, tag (chuẩn hóa), timestamp; mỗi (user, phim, tag) một dòng.
    before: nếu có (timestamp, giây) thì chỉ giữ tag tạo TRƯỚC mốc đó (tránh rò rỉ tương lai)."""
    t = tags.copy()
    if before is not None:
        t = t[t.timestamp < before]
    t["raw_norm"] = t.tag.map(lambda x: normalize_tag(x, stem=False))
    if drop_non_domain:
        t = t[~t.raw_norm.isin(NON_DOMAIN)]
    t["tag"] = t.tag.map(lambda x: normalize_tag(x, stem=stem))
    t = t[t.tag != ""]
    return (t.sort_values("timestamp").drop_duplicates(["userId", "movieId", "tag"])
            [["userId", "movieId", "tag", "timestamp"]].reset_index(drop=True))


def movie_tag_counts(clean):
    """Số user gắn mỗi tag cho mỗi phim (dùng làm TF thô ở Ngày 11)."""
    return clean.groupby(["movieId", "tag"]).size().rename("count").reset_index()


def top_n_vocab(clean, n):
    """n tag tiêu biểu nhất = n tag xuất hiện ở nhiều phim nhất [L4 tr.13 'Top 100 từ'].
    Bằng nhau thì xếp theo chữ cái để kết quả ổn định."""
    df = clean.groupby("tag").movieId.nunique().rename("movies").reset_index()
    return df.sort_values(["movies", "tag"], ascending=[False, True]).head(n).tag.tolist()


def genre_lists(movies, drop=()):
    """Danh sách thể loại mỗi phim; '(no genres listed)' -> rỗng; drop: thể loại bỏ qua."""
    g = movies.set_index("movieId").genres.str.split("|")
    return g.map(lambda xs: [x for x in xs if x != GENRE_MISSING and x not in drop])


# ---------------------------------------------------------------------------
# Ngày 11: TF-IDF [L4 tr.9 đến 12], cosine [L4 tr.14], láng giềng gần nhất [L4 tr.15]
# Tự viết bằng numpy (không dùng scikit-learn).
# ---------------------------------------------------------------------------

def tfidf(counts):
    """counts: ma trận số lần xuất hiện (văn bản × thuật ngữ).
    TF(i, j)  = count(i, j) / tổng count của văn bản j   (chuẩn hóa theo độ dài, tr.9)
    IDF(i)    = log(N / n(i)), N = số văn bản, n(i) = số văn bản chứa i (tr.10)
    TF-IDF    = TF * IDF (tr.10). Thuật ngữ không xuất hiện ở văn bản nào: IDF = 0.
    Cơ số log không ảnh hưởng cosine (đổi cơ số = nhân mọi IDF với cùng một hằng số)."""
    C = np.asarray(counts, dtype=np.float64)
    length = C.sum(axis=1, keepdims=True)
    tf = np.divide(C, length, out=np.zeros_like(C), where=length > 0)
    n_i = (C > 0).sum(axis=0)
    idf = np.where(n_i > 0, np.log(len(C) / np.maximum(n_i, 1)), 0.0)
    return tf * idf, idf


def l2_normalize(X):
    """Chia mỗi dòng cho độ dài của nó; dòng toàn 0 giữ nguyên (cosine với nó = 0)."""
    norm = np.linalg.norm(X, axis=1, keepdims=True)
    return np.divide(X, norm, out=np.zeros_like(X), where=norm > 0)


def cosine(a, b):
    """sim(a, b) = a·b / (|a|·|b|)  [L4 tr.14]; 0 nếu một vector bằng 0."""
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    return float(a @ b / (na * nb)) if na > 0 and nb > 0 else 0.0


class ContentModel:
    """Vector TF-IDF cho mọi phim từ thể loại + tag (mỗi phim là một 'văn bản').

    use_genres, use_tags: chọn nguồn; n_tags: chỉ giữ n tag tiêu biểu (top_n_vocab), None = tất cả;
    tags_before: chỉ dùng tag tạo trước mốc (giây) để tránh rò rỉ; drop_genres: thể loại bỏ qua.
    Thuật ngữ thể loại có tiền tố 'g:', tag có tiền tố 't:' (nên 'g:comedy' khác 't:comedy').
    extra_terms: DataFrame (movieId, term, count) thêm vào (Ngày 13b); extra_min_df: số phim tối thiểu."""

    def __init__(self, movies, tags=None, use_genres=True, use_tags=True, n_tags=None,
                 tags_before=None, drop_genres=("IMAX",), extra_terms=None, extra_min_df=2):
        self.movie_ids = movies.movieId.to_numpy()
        self.index = {m: i for i, m in enumerate(self.movie_ids)}
        rows = []
        if use_genres:
            g = genre_lists(movies, drop=drop_genres)
            rows += [(m, "g:" + x.lower(), 1) for m, xs in g.items() for x in xs]
        if use_tags and tags is not None:
            clean = clean_tags(tags, before=tags_before)
            if n_tags is not None:
                clean = clean[clean.tag.isin(set(top_n_vocab(clean, n_tags)))]
            rows += [(m, "t:" + t, c) for m, t, c in movie_tag_counts(clean).itertuples(index=False)]
        if extra_terms is not None:
            # Ngày 13b: thuật ngữ thêm (movieId, term, count), ví dụ thập kỷ, đạo diễn. Bỏ thuật ngữ có ở
            # ít hơn extra_min_df phim: loại từ "quá hiếm" [L4 tr.25], vì thuật ngữ chỉ có ở 1 phim không
            # làm phim nào giống phim nào, chỉ làm loãng vector.
            ex = extra_terms[extra_terms.movieId.isin(self.index)]
            df_ = ex.groupby("term").movieId.nunique()
            ex = ex[ex.term.isin(df_[df_ >= extra_min_df].index)]
            rows += list(ex[["movieId", "term", "count"]].itertuples(index=False, name=None))
        df = pd.DataFrame(rows, columns=["movieId", "term", "count"])
        self.terms = sorted(df.term.unique())
        tidx = {t: j for j, t in enumerate(self.terms)}
        C = np.zeros((len(self.movie_ids), len(self.terms)), dtype=np.float32)
        r = df.movieId.map(self.index).to_numpy()
        c = df.term.map(tidx).to_numpy()
        np.add.at(C, (r, c), df["count"].to_numpy(dtype=np.float32))
        W, self.idf = tfidf(C)
        self.weights = W.astype(np.float32)
        self.X = l2_normalize(self.weights)          # dòng đã chuẩn hóa: cosine = tích vô hướng
        self.has_content = np.linalg.norm(self.weights, axis=1) > 0

    def vector(self, movie_id):
        return self.X[self.index[movie_id]]

    def sims_to(self, vec):
        """Cosine giữa một vector (đã hoặc chưa chuẩn hóa) và mọi phim."""
        n = np.linalg.norm(vec)
        return self.X @ (vec / n) if n > 0 else np.zeros(len(self.movie_ids), dtype=np.float32)

    def similar_items(self, movie_id, k=10, min_sim=0.0, max_sim=1.0, exclude=()):
        """k phim giống movie_id nhất theo cosine [L4 tr.14 đến 15].
        min_sim: bỏ láng giềng quá xa; max_sim < 1: bỏ phim gần như trùng (ngưỡng trên, tr.15:
        tránh gợi ý thứ user đã biết). Bằng điểm: giữ thứ tự movieId (sắp xếp ổn định).
        Trả list (movieId, sim)."""
        s = self.sims_to(self.vector(movie_id))
        order = np.argsort(-s, kind="stable")
        out, skip = [], set(exclude) | {movie_id}
        for i in order:
            if s[i] <= 0 or s[i] < min_sim or len(out) >= k:
                break
            m = self.movie_ids[i]
            if m in skip or s[i] > max_sim + 1e-9:
                continue
            out.append((m, float(s[i])))
        return out


# ---------------------------------------------------------------------------
# Ngày 12: hồ sơ user theo Rocchio [L4 tr.18 đến 19]
# ---------------------------------------------------------------------------

def rocchio_profile(X, liked_idx, disliked_idx=(), alpha=0.0, q0=None, beta=1.0, gamma=0.0):
    """Q = alpha·Q0 + beta·mean(d+) − gamma·mean(d−)  [L4 tr.18].
    X: vector phim đã chuẩn hóa L2 (mỗi phim đóng góp như nhau); liked_idx = D+, disliked_idx = D−.
    Không có truy vấn ban đầu thì q0 = None (alpha không dùng). D+ hoặc D− rỗng thì bỏ số hạng đó."""
    q = np.zeros(X.shape[1], dtype=np.float64)
    if q0 is not None:
        q += alpha * q0
    if len(liked_idx):
        q += beta * X[list(liked_idx)].mean(axis=0)
    if gamma and len(disliked_idx):
        q -= gamma * X[list(disliked_idx)].mean(axis=0)
    return q


def make_rocchio(model, train, beta=1.0, gamma=0.0, neg_max=2.0, candidate_mask=None,
                 fallback=None):
    """recommend(u, seen, k) cho evaluate(): xếp phim theo cosine(Q_u, phim).
    D+ = phim u chấm >= POSITIVE trong train; D− = phim u chấm <= neg_max (chỉ dùng khi gamma > 0).
    candidate_mask: mảng bool theo model.movie_ids (hoặc hàm u -> mảng bool) chỉ định phim được gợi ý.
    fallback: danh sách xếp hạng (hoặc hàm u -> danh sách) dùng khi Q_u = 0 (user không có phim thích
    nào có nội dung).
    Bằng điểm: thứ tự movieId. Trả thêm thuộc tính .n_fallback (số user phải dùng fallback)."""
    from common import POSITIVE
    pos = train[train.rating >= POSITIVE].groupby("userId").movieId.apply(list).to_dict()
    neg = train[train.rating <= neg_max].groupby("userId").movieId.apply(list).to_dict()
    idx = model.index

    def recommend(u, seen, k):
        lk = [idx[m] for m in pos.get(u, []) if m in idx]
        dl = [idx[m] for m in neg.get(u, []) if m in idx]
        q = rocchio_profile(model.X, lk, dl, beta=beta, gamma=gamma)
        mask = candidate_mask(u) if callable(candidate_mask) else candidate_mask
        if np.linalg.norm(q) == 0 or not np.any(model.X @ q):
            recommend.n_fallback += 1
            fb = fallback(u) if callable(fallback) else fallback
            if fb is None:
                return []
            return [m for m in fb if m not in seen][:k]
        s = (model.X @ q).astype(np.float64)
        if mask is not None:
            s[~mask] = -np.inf
        out = []
        for i in np.argsort(-s, kind="stable"):
            if not np.isfinite(s[i]):
                break
            m = model.movie_ids[i]
            if m not in seen:
                out.append(m)
                if len(out) == k:
                    break
        return out

    recommend.n_fallback = 0
    return recommend
