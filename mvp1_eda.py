"""E10 (Ngày 10): EDA thể loại và tag, làm sạch tag theo [L4 tr.13].

Chạy: MPLBACKEND=Agg .venv/bin/python mvp1_eda.py
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import load, time_split, POSITIVE
from content import (load_tags, clean_tags, normalize_tag, movie_tag_counts, top_n_vocab,
                     genre_lists, NON_DOMAIN, GENRE_MISSING)

N_VALUES = [100, 500]

ratings, movies = load()
tags = load_tags()
rated = set(ratings.movieId)
n_movies = len(movies)

# ---------- 1. Thể loại ----------
g = genre_lists(movies)
n_genre = g.map(len)
print("E10 THỂ LOẠI")
print(f"  {n_movies} phim; {movies.genres.eq(GENRE_MISSING).sum()} phim '(no genres listed)'")
print(f"  số thể loại mỗi phim: TB {n_genre.mean():.2f}, trung vị {n_genre.median():.0f},"
      f" tối đa {n_genre.max()}; phim 1 thể loại: {(n_genre == 1).mean():.1%}")
gc = g.explode().dropna().value_counts()
print(f"  {len(gc)} thể loại: " + ", ".join(f"{k} {v}" for k, v in gc.items()))

# ---------- 2. Tag thô ----------
print("\nE10 TAG THÔ")
print(f"  {len(tags)} lượt gắn tag, {tags.tag.nunique()} tag khác nhau (phân biệt hoa thường),"
      f" {tags.movieId.nunique()} phim có tag ({tags.movieId.nunique() / n_movies:.1%}),"
      f" {tags.userId.nunique()} user gắn tag")
top_user = tags.userId.value_counts()
print(f"  user gắn nhiều nhất: {top_user.index[0]} với {top_user.iloc[0]} lượt"
      f" ({top_user.iloc[0] / len(tags):.1%}); 5 user đầu: {top_user.head(5).sum() / len(tags):.1%}")
print(f"  tag thô phổ biến nhất: " + ", ".join(f"'{k}' {v}" for k, v in tags.tag.value_counts().head(8).items()))

# ---------- 3. Làm sạch từng bước ----------
print("\nE10 LÀM SẠCH TỪNG BƯỚC (số tag khác nhau)")
steps = [("thô", tags.tag),
         ("chữ thường + bỏ khoảng trắng thừa", tags.tag.str.lower().str.split().str.join(" ")),
         ("+ bỏ dấu câu (gộp biến thể chính tả)", tags.tag.map(lambda x: normalize_tag(x, stem=False))),
         ("+ bỏ 's' số nhiều (stemming nhẹ)", tags.tag.map(normalize_tag))]
for name, s in steps:
    print(f"  {name:40s} {s.nunique()}")
raw_norm = tags.tag.map(lambda x: normalize_tag(x, stem=False))
nd = raw_norm.isin(NON_DOMAIN)
print(f"  tag không thuộc lĩnh vực bị xóa: {nd.sum()} lượt, {raw_norm[nd].nunique()} tag"
      f" ({', '.join(sorted(raw_norm[nd].unique()))})")
clean = clean_tags(tags)
print(f"  sau làm sạch + bỏ trùng (user, phim, tag): {len(clean)} lượt, {clean.tag.nunique()} tag,"
      f" {clean.movieId.nunique()} phim có tag")
genre_words = {normalize_tag(x) for x in gc.index}
dup_genre = sorted(set(clean.tag) & genre_words)
print(f"  tag trùng tên thể loại: {len(dup_genre)} ({', '.join(dup_genre)})")

# ---------- 4. Phân bố tag ----------
mtc = movie_tag_counts(clean)
per_movie = mtc.groupby("movieId").tag.nunique()
movies_per_tag = mtc.groupby("tag").movieId.nunique()
print("\nE10 PHÂN BỐ TAG (sau làm sạch)")
print(f"  số tag khác nhau mỗi phim (chỉ phim có tag): TB {per_movie.mean():.2f},"
      f" trung vị {per_movie.median():.0f}, tối đa {per_movie.max()};"
      f" phim chỉ 1 tag: {(per_movie == 1).mean():.1%}")
print(f"  phim thiếu tag: {n_movies - len(per_movie)}/{n_movies} ({1 - len(per_movie) / n_movies:.1%});"
      f" trong số phim có rating: {len(rated - set(per_movie.index))}/{len(rated)}")
rare = (movies_per_tag == 1)
print(f"  tag hiếm (chỉ ở 1 phim): {rare.sum()}/{len(movies_per_tag)} ({rare.mean():.1%});"
      f" tag ở >= 5 phim: {(movies_per_tag >= 5).sum()}")
print(f"  tag phổ biến nhất (số phim): " + ", ".join(
    f"{k} {v}" for k, v in movies_per_tag.sort_values(ascending=False).head(10).items()))

# Tag tập trung vào phim nhiều rating?
cnt = ratings.movieId.value_counts()
has_tag = cnt.index.isin(per_movie.index)
print(f"  phim có tag chiếm {cnt[has_tag].sum() / cnt.sum():.1%} tổng số rating;"
      f" số rating TB: phim có tag {cnt[has_tag].mean():.1f}, phim không tag {cnt[~has_tag].mean():.1f}")

# ---------- 5. Giữ n tag tiêu biểu [L4 tr.13] ----------
print("\nE10 GIỮ n TAG TIÊU BIỂU (tag ở nhiều phim nhất)")
for n in N_VALUES + [len(movies_per_tag)]:
    vocab = set(top_n_vocab(clean, n))
    kept = mtc[mtc.tag.isin(vocab)]
    pm = kept.groupby("movieId").tag.nunique()
    lab = f"n = {n}" if n in N_VALUES else f"tất cả ({n})"
    print(f"  {lab:14s}: {len(kept)}/{len(mtc)} cặp (phim, tag) còn lại ({len(kept) / len(mtc):.1%});"
          f" phim còn >= 1 tag {len(pm)}; TB {pm.mean():.2f} tag/phim;"
          f" tag ít phổ biến nhất được giữ có ở {movies_per_tag[list(vocab)].min()} phim")

# ---------- 6. Thời gian: tag có trước mốc time_split không ----------
train, test = time_split(ratings)
cutoff = train.timestamp.max() + 1
pre = clean_tags(tags, before=cutoff)
liked_test = set(test[test.rating >= POSITIVE].movieId)
pm_pre = set(pre.movieId)
print("\nE10 THỜI GIAN (so với mốc time_split 2016-03-22)")
print(f"  tag tạo trước mốc: {len(pre)}/{len(clean)} lượt ({len(pre) / len(clean):.1%}),"
      f" {pre.movieId.nunique()} phim có tag trước mốc")
print(f"  phim được thích trong test: {len(liked_test)}; có tag trước mốc: {len(liked_test & pm_pre)}"
      f" ({len(liked_test & pm_pre) / len(liked_test):.1%}); có tag bất kỳ lúc nào:"
      f" {len(liked_test & set(clean.movieId))} ({len(liked_test & set(clean.movieId)) / len(liked_test):.1%})")
new_items = liked_test - set(train.movieId)
print(f"  phim mới (không có trong train) được thích trong test: {len(new_items)};"
      f" có thể loại: {sum(len(g.get(m, [])) > 0 for m in new_items)}; có tag trước mốc:"
      f" {len(new_items & pm_pre)}")

# ---------- Hình ----------
fig, axes = plt.subplots(1, 3, figsize=(16, 4.3))
ax = axes[0]
gc.sort_values().plot.barh(ax=ax, color="C0")
ax.set_xlabel("số phim")
ax.set_ylabel("")
ax.set_title("Thể loại")
ax = axes[1]
vals = per_movie.value_counts().sort_index()
ax.bar(vals.index, vals.values, color="C0", width=0.8)
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xlabel("số tag khác nhau của phim (thang log)")
ax.set_ylabel("số phim (thang log)")
ax.set_title(f"Tag mỗi phim ({len(per_movie)} phim có tag,\n"
             f"{n_movies - len(per_movie)} phim không có tag)")
ax = axes[2]
mt = movies_per_tag.value_counts().sort_index()
ax.bar(mt.index, mt.values, color="C1", width=0.8)
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xlabel("số phim mang tag (thang log)")
ax.set_ylabel("số tag (thang log)")
ax.set_title(f"Độ phổ biến của tag ({rare.mean():.0%} tag chỉ ở 1 phim)")
for a in axes:
    a.spines[["top", "right"]].set_visible(False)
plt.tight_layout()
plt.savefig("Figure/e10_genres_tags.png", dpi=150)
plt.close(fig)
