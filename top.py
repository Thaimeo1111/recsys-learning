"""E4 (Ngày 5): độ tập trung lượt thích, so với Long Tail [L1 tr.10].

Chạy: MPLBACKEND=Agg .venv/bin/python top.py
"""
import numpy as np
import matplotlib.pyplot as plt
from common import load, time_split, POSITIVE

TOP_FRACS = [0.01, 0.10, 0.20, 0.50]


def concentration(ratings, threshold=POSITIVE, strict=False, fracs=TOP_FRACS):
    """% lượt thích nằm ở top x% phim (xếp theo số lượt thích giảm dần).

    Mẫu số số phim = mọi phim có ít nhất 1 rating (kể cả phim 0 lượt thích).
    strict=True dùng rating > threshold (cách L1 tr.10 ghi "rated > 3").
    """
    liked = ratings.rating > threshold if strict else ratings.rating >= threshold
    likes = (ratings[liked].movieId.value_counts()
             .reindex(ratings.movieId.unique(), fill_value=0)
             .sort_values(ascending=False).to_numpy())
    share = np.cumsum(likes) / likes.sum()
    n = len(likes)
    out = {f: share[max(1, int(round(f * n))) - 1] for f in fracs}
    return likes, share, out


def report(name, ratings, **kw):
    likes, share, out = concentration(ratings, **kw)
    n_zero = int((likes == 0).sum())
    cells = ", ".join(f"top {f:.0%} -> {v:.1%}" for f, v in out.items())
    print(f"E4 {name}: {len(likes)} phim, {likes.sum()} lượt thích, "
          f"{n_zero} phim ({n_zero / len(likes):.1%}) không có lượt thích | {cells}")
    return likes, share, out


ratings, _ = load()
train, _ = time_split(ratings)

likes, share, out = report("toàn bộ, rating >= 4", ratings)
report("toàn bộ, rating > 3 (như L1 tr.10)", ratings, threshold=3.0, strict=True)
report("train (time_split), rating >= 4", train)

# Hình: trái = lượt thích theo thứ hạng phim (trục y log), phải = % lượt thích cộng dồn
COLOR = "#2a6fdb"
x_pct = np.arange(1, len(likes) + 1) / len(likes) * 100
fig, axes = plt.subplots(1, 2, figsize=(12, 4))

ax = axes[0]
ax.plot(x_pct, np.where(likes > 0, likes, np.nan), color=COLOR, linewidth=2)
ax.set_yscale("log")
ax.set_xlim(-2, 102)
zero_from = (likes > 0).sum() / len(likes) * 100
ax.axvspan(zero_from, 100, color="0.9")
ax.text((zero_from + 100) / 2, 3, f"{100 - zero_from:.0f}% phim:\n0 lượt thích",
        ha="center", fontsize=9, color="0.3")
ax.set_xlabel("thứ hạng phim (% số phim, nhiều lượt thích nhất bên trái)")
ax.set_ylabel("số lượt thích (rating ≥ 4), thang log")
ax.set_title("Lượt thích theo thứ hạng phim")

ax = axes[1]
ax.plot(x_pct, share * 100, color=COLOR, linewidth=2)
for f, v in out.items():
    ax.plot(f * 100, v * 100, "o", color=COLOR, markersize=8,
            markeredgecolor="white", markeredgewidth=2)
    ax.annotate(f"top {f:.0%}: {v:.0%}", (f * 100, v * 100),
                textcoords="offset points", xytext=(8, -14), fontsize=9)
ax.set_xlabel("top % số phim")
ax.set_ylabel("% tổng lượt thích (cộng dồn)")
ax.set_ylim(0, 105)
ax.set_title("Độ tập trung lượt thích")

for ax in axes:
    ax.grid(alpha=0.3)
    ax.spines[["top", "right"]].set_visible(False)
fig.suptitle("ml-latest-small, toàn bộ ratings, thích = rating ≥ 4")
plt.tight_layout()
plt.savefig("Figure/long_tail.png", dpi=150)
plt.show()
