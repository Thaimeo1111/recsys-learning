"""E11 (Ngày 11): TF-IDF trên thể loại + tag, cosine item-item, similar_items(movie_id, k).

Chạy: MPLBACKEND=Agg .venv/bin/python mvp1_similar.py
1. Tính tay một ví dụ nhỏ (3 phim) và so với content.tfidf / cosine.
2. Dựng 4 biến thể: chỉ thể loại; thể loại + mọi tag; thể loại + 500 tag; thể loại + 100 tag.
3. Kiểm tay 5 phim quen thuộc: in 5 phim giống nhất ở từng biến thể.
4. Thống kê trên 500 phim nhiều rating nhất: độ giống TB của top-10, tỉ lệ láng giềng bằng điểm 1.0,
   độ trùng top-10 giữa các biến thể; ảnh hưởng của ngưỡng trên max_sim [L4 tr.15].
Demo dùng mọi tag (không chấm điểm nên không có rò rỉ); Ngày 12 dùng tags_before = mốc chia.
"""
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import load
from content import load_tags, tfidf, cosine, l2_normalize, ContentModel

# ---------- 1. Ví dụ tính tay ----------
# Thuật ngữ: g:comedy, g:drama, t:dark.  A = {comedy, drama}; B = {comedy}; C = {drama, dark x2}
C = np.array([[1, 1, 0], [1, 0, 0], [0, 1, 2]], dtype=float)
W, idf = tfidf(C)
hand_idf = np.array([np.log(3 / 2), np.log(3 / 2), np.log(3 / 1)])
hand_W = np.array([[0.5, 0.5, 0], [1, 0, 0], [0, 1 / 3, 2 / 3]]) * hand_idf
assert np.allclose(idf, hand_idf) and np.allclose(W, hand_W)
hand_cos = {("A", "B"): 1 / np.sqrt(2),
            ("A", "C"): (hand_W[0] @ hand_W[2]) / (np.linalg.norm(hand_W[0]) * np.linalg.norm(hand_W[2])),
            ("B", "C"): 0.0}
got = {("A", "B"): cosine(W[0], W[1]), ("A", "C"): cosine(W[0], W[2]), ("B", "C"): cosine(W[1], W[2])}
for key in hand_cos:
    assert abs(hand_cos[key] - got[key]) < 1e-12
print("E11 ví dụ tính tay: IDF =", np.round(idf, 4), "| TF-IDF A, B, C =",
      [list(np.round(w, 4)) for w in W])
print("E11 cosine (tay = hàm): " + ", ".join(f"{a}-{b} {got[(a, b)]:.4f}" for a, b in got))

# ---------- 2. Bốn biến thể ----------
ratings, movies = load()
tags = load_tags()
titles = movies.set_index("movieId").title
variants = {
    "chỉ thể loại": dict(use_tags=False),
    "thể loại + mọi tag": dict(),
    "thể loại + 500 tag": dict(n_tags=500),
    "thể loại + 100 tag": dict(n_tags=100),
}
models = {}
for name, kw in variants.items():
    t0 = time.perf_counter()
    models[name] = mdl = ContentModel(movies, tags, **kw)
    dt = time.perf_counter() - t0
    print(f"E11 {name:20s}: {len(mdl.terms)} thuật ngữ, {mdl.has_content.sum()} phim có vector khác 0,"
          f" dựng trong {dt:.2f} s")
mdl = models["thể loại + mọi tag"]
t0 = time.perf_counter()
for m in movies.movieId.head(200):
    mdl.similar_items(m, k=10)
print(f"E11 similar_items: TB {(time.perf_counter() - t0) / 200 * 1000:.1f} ms mỗi lần gọi (9742 phim)")
top_idf = sorted(zip(mdl.idf, mdl.terms))
print("E11 IDF thấp nhất (thuật ngữ phổ biến): " + ", ".join(f"{t} {v:.2f}" for v, t in top_idf[:5]))

# ---------- 3. Kiểm tay 5 phim quen ----------
FAMILIAR = [1, 2571, 858, 1721, 4993]  # Toy Story, Matrix, Godfather, Titanic, LOTR 1
for mid in FAMILIAR:
    print(f"\nE11 [{titles[mid]}] thể loại: {movies.set_index('movieId').genres[mid]};"
          f" tag: {', '.join(t[2:] for t, w in zip(mdl.terms, mdl.weights[mdl.index[mid]]) if w > 0 and t.startswith('t:'))[:150]}")
    for name, m in models.items():
        sims = m.similar_items(mid, k=5)
        print(f"   {name:20s}: " + "; ".join(f"{titles[x][:28]} {s:.2f}" for x, s in sims))

# ---------- 4. Thống kê trên 500 phim nhiều rating nhất ----------
popular = ratings.movieId.value_counts().index[:500].to_numpy()
print("\nE11 thống kê top-10 láng giềng của 500 phim nhiều rating nhất")
tops = {}
for name, m in models.items():
    res = [m.similar_items(x, k=10) for x in popular]
    tops[name] = [set(i for i, _ in r) for r in res]
    sims = np.array([[s for _, s in r] + [np.nan] * (10 - len(r)) for r in res])
    print(f"   {name:20s}: độ giống TB {np.nanmean(sims):.3f}; láng giềng có sim >= 0.999:"
          f" {np.nanmean(sims >= 0.999):.1%}; phim có đủ 10 láng giềng sim > 0: {np.mean([len(r) == 10 for r in res]):.1%}")
names = list(models)
for a in names[1:]:
    ov = np.mean([len(x & y) / 10 for x, y in zip(tops[names[0]], tops[a])])
    print(f"   trùng top-10 giữa 'chỉ thể loại' và '{a}': {ov:.1%}")
for a, b in [("thể loại + mọi tag", "thể loại + 500 tag"), ("thể loại + mọi tag", "thể loại + 100 tag")]:
    ov = np.mean([len(x & y) / 10 for x, y in zip(tops[a], tops[b])])
    print(f"   trùng top-10 giữa '{a}' và '{b}': {ov:.1%}")

# Ngưỡng trên [L4 tr.15]: bỏ phim gần như trùng (sim > max_sim)
g = models["chỉ thể loại"]
print("\nE11 ngưỡng trên max_sim, biến thể 'chỉ thể loại', Toy Story:")
for ms in [1.0, 0.99, 0.9]:
    sims = g.similar_items(1, k=5, max_sim=ms)
    print(f"   max_sim {ms}: " + "; ".join(f"{titles[x][:28]} {s:.2f}" for x, s in sims))

# ---------- Hình: phân bố độ giống của láng giềng thứ 1 và thứ 10 ----------
fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharey=True)
for ax, rank in zip(axes, [1, 10]):
    for i, (name, m) in enumerate(models.items()):
        vals = [r[rank - 1][1] for r in (m.similar_items(x, k=10) for x in popular) if len(r) >= rank]
        ax.hist(vals, bins=np.linspace(0, 1, 41), histtype="step", linewidth=2, color=f"C{i}", label=name)
    ax.set_xlabel(f"cosine với láng giềng thứ {rank}")
    ax.set_title(f"Láng giềng thứ {rank} (500 phim nhiều rating nhất)")
    ax.spines[["top", "right"]].set_visible(False)
axes[0].set_ylabel("số phim")
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=4, fontsize=9, frameon=False)
plt.tight_layout(rect=(0, 0.08, 1, 1))
plt.savefig("Figure/e11_neighbor_sims.png", dpi=150)
plt.close(fig)
