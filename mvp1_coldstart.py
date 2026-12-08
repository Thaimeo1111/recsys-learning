"""E14 (Ngày 13): phim chưa ai đánh giá (cold start phía phim): content-based so với popularity.

Chạy: MPLBACKEND=Agg .venv/bin/python mvp1_coldstart.py

Phim mới (tại mốc chia) = phim chưa có rating nào trong train, có rating đầu tiên trong cửa sổ test.
1. Quy mô: bao nhiêu phần trăm phim user thích trong test là phim mới (popularity, Bayes, khung thời gian
   và item-item không bao giờ gợi ý được nhóm này).
2. Nhiệm vụ "chỉ xếp phim mới": ứng viên = phim mới của cửa sổ; đáp án = phim mới user thích (>= 4) trong
   test; user không thích phim mới nào thì bỏ qua. Hệ thống:
   - popularity theo train: không có điểm cho phim mới, nên Recall = 0 (tính thẳng bằng evaluate để thấy);
   - random trong nhóm phim mới (5 seed, TB ± độ lệch chuẩn);
   - thể loại phổ biến (không cá nhân hóa, ngoài slides): điểm phim = TB qua các thể loại của phim của
     tỉ lệ lượt thích trong train thuộc thể loại đó;
   - Rocchio [L4 tr.18] (γ = 0): chỉ thể loại; + 500 tag trước mốc (phim mới có 0 tag trước mốc, xem E10);
     + mọi tag đến hết dữ liệu: có rò rỉ, chỉ để tham chiếu "nếu tag có sẵn từ đầu".
   Hai cách chấm: (a) time_split; (b) gộp 7 mốc không chồng nhau (E8).
   Không làm cách (c) (theo từng user): tập "phim mới" của từng user cần biết phim nào đã phát hành ở t_u,
   dữ liệu không có ngày phát hành (năm trong title là việc của Ngày 13b).
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import load, time_split, evaluate, rolling_windows, cluster_bootstrap, POSITIVE
from baselines import popularity_ranking, make_recommender
from content import load_tags, ContentModel, make_rocchio, rocchio_profile

ratings, movies = load()
tags = load_tags()
first_seen = ratings.groupby("movieId").timestamp.min()
genres = movies.set_index("movieId").genres.str.split("|")
SEEDS = (0, 1, 2, 3, 4)


def genre_pop_ranking(train, cands):
    """Thể loại phổ biến: điểm phim = TB qua thể loại của phim của tỉ lệ lượt thích trong train."""
    liked = train[train.rating >= POSITIVE].movieId
    share = genres.reindex(liked).explode().value_counts(normalize=True)
    score = {m: np.mean([share.get(g, 0.0) for g in genres[m]]) for m in cands}
    return sorted(cands, key=lambda m: (-score[m], m))


def make_random_pool(pool, seed):
    rng = np.random.default_rng(seed)

    def rec(u, seen, k):
        c = [m for m in pool if m not in seen]
        return rng.choice(c, min(k, len(c)), replace=False).tolist()
    return rec


def run(train, test, cut, part):
    new = sorted(set(test.movieId) - set(train.movieId))
    assert (first_seen.loc[new] >= cut).all()
    test_new = test[test.movieId.isin(new)]
    liked = test[test.rating >= POSITIVE]
    share = {"part": part, "n_new": len(new),
             "liked_new": int(liked.movieId.isin(new).sum()), "liked_all": len(liked),
             "users_new": test_new[test_new.rating >= POSITIVE].userId.nunique()}
    gp_rank = genre_pop_ranking(train, new)
    models = {}
    systems = {"popularity (train)": make_recommender(popularity_ranking(train)),
               "thể loại phổ biến": make_recommender(gp_rank)}
    for s in SEEDS:
        systems[f"random seed {s}"] = make_random_pool(new, s)
    for name, kw, before in [("Rocchio chỉ thể loại", dict(use_tags=False), cut),
                             ("Rocchio + 500 tag", dict(n_tags=500), cut),
                             ("Rocchio + mọi tag (rò rỉ)", dict(), None)]:
        model = ContentModel(movies, tags, tags_before=before, **kw)
        mask = np.isin(model.movie_ids, new)
        systems[name] = make_rocchio(model, train, candidate_mask=mask, fallback=gp_rank)
        models[name] = (model, mask)
    # Thứ hạng phần trăm của từng phim mới user thích trong nhóm phim mới (0.5 = ngẫu nhiên, 1 = đầu bảng)
    gp_score = pd.Series(-np.arange(len(gp_rank), dtype=float), index=gp_rank).reindex(new).to_numpy()
    pos = train[train.rating >= POSITIVE].groupby("userId").movieId.apply(list)
    truth = test_new[test_new.rating >= POSITIVE].groupby("userId").movieId.apply(list)
    new_arr = np.array(new)
    for u, rel in truth.items():
        if u not in set(train.userId):
            continue
        is_rel = np.isin(new_arr, rel)
        scores = {"thể loại phổ biến": gp_score}
        for name, (model, mask) in models.items():
            lk = [model.index[m] for m in pos.get(u, []) if m in model.index]
            q = rocchio_profile(model.X, lk)
            scores[name] = (model.X[[model.index[m] for m in new]] @ q)
        for name, sc in scores.items():
            srt = np.sort(sc)
            lo = np.searchsorted(srt, sc[is_rel], "left")
            hi = np.searchsorted(srt, sc[is_rel], "right")
            pct = (lo + 0.5 * (hi - lo) - 0.5) / (len(sc) - 1)   # bỏ chính nó, bằng điểm tính một nửa
            pr_rows.append({"part": part, "user": u, "system": name, "value": pct.mean(),
                            "top10pct": np.mean(pct >= 0.9)})
    rows = []
    for name, fn in systems.items():
        res = evaluate(fn, train, test_new)
        rows.append(pd.DataFrame({"system": name, "part": part, "user": res["users"],
                                  "recall": res["recalls"], "ndcg": res["ndcgs"]}))
    return share, rows


shares, rows, pr_rows = [], [], []
tr, te = time_split(ratings)
s, r = run(tr, te, te.timestamp.min(), "time_split")
shares.append(s)
rows_a = r
for lab, a, b in rolling_windows(ratings):
    s, r = run(a, b, b.timestamp.min(), lab)
    shares.append(s)
    rows += r

sh = pd.DataFrame(shares)
sh["tỉ lệ"] = sh.liked_new / sh.liked_all
print("E14 quy mô: phim mới trong cửa sổ test, lượt thích rơi vào phim mới")
print(sh.to_string(index=False, float_format=lambda x: f"{x:.1%}"))
pooled = sh[sh.part != "time_split"]
print(f"   gộp 7 mốc: {pooled.liked_new.sum()} / {pooled.liked_all.sum()} lượt thích"
      f" = {pooled.liked_new.sum() / pooled.liked_all.sum():.1%} rơi vào phim mới")

ORDER = ["popularity (train)", "random", "thể loại phổ biến", "Rocchio chỉ thể loại",
         "Rocchio + 500 tag", "Rocchio + mọi tag (rò rỉ)"]
summary = {}
for proto, rr in [("(a) time_split", rows_a), ("(b) gộp 7 mốc", rows)]:
    df = pd.concat(rr, ignore_index=True)
    rnd = df[df.system.str.startswith("random")]
    seed_means = rnd.groupby("system").recall.mean()
    rnd_user = rnd.groupby(["part", "user"])[["recall", "ndcg"]].mean().reset_index().assign(system="random")
    df = pd.concat([df[~df.system.str.startswith("random")], rnd_user], ignore_index=True)
    base = df[df.system == "thể loại phổ biến"].set_index(["part", "user"]).recall
    n = df[df.system == "random"].shape[0]
    print(f"\n-- {proto}, nhiệm vụ chỉ xếp phim mới: {n} lượt chấm,"
          f" {df[df.system == 'random'].user.nunique()} user")
    print(f"   random 5 seed: Recall@10 TB {seed_means.mean():.4f} ± {seed_means.std(ddof=1):.4f} (độ lệch chuẩn qua seed)")
    for name in ORDER:
        d = df[df.system == name]
        m, lo, hi = cluster_bootstrap(d.rename(columns={"recall": "value"}))
        diff = (d.set_index(["part", "user"]).recall - base).rename("value").reset_index()
        dm, dlo, dhi = cluster_bootstrap(diff)
        summary[(proto, name)] = (m, lo, hi)
        print(f"   {name:26s} recall {m:.4f} [{lo:.4f}, {hi:.4f}]  ndcg {d.ndcg.mean():.4f}"
              + ("" if name == "thể loại phổ biến" else f" | − thể loại phổ biến {dm:+.4f} [{dlo:+.4f}, {dhi:+.4f}]"))

print("\nE14 thứ hạng phần trăm TB của phim mới user thích, trong nhóm phim mới của cửa sổ"
      " (0.5 = ngẫu nhiên) [CI 95%, bootstrap theo user]; tỉ lệ phim thích lọt top 10% nhóm")
pr = pd.DataFrame(pr_rows)
pr_summary = {}
for proto, d0 in [("(a) time_split", pr[pr.part == "time_split"]), ("(b) gộp 7 mốc", pr[pr.part != "time_split"])]:
    print(f"-- {proto}")
    for name in ORDER[2:]:
        d = d0[d0.system == name]
        m, lo, hi = cluster_bootstrap(d)
        dm, dlo, dhi = cluster_bootstrap(d.assign(value=d.value - 0.5))
        pr_summary[(proto, name)] = (m, lo, hi)
        print(f"   {name:26s} {m:.3f} [{lo:.3f}, {hi:.3f}]  top 10%: {d.top10pct.mean():.1%}"
              f"  | − ngẫu nhiên {dm:+.3f} [{dlo:+.3f}, {dhi:+.3f}]")

# ---------- Hình ----------
fig, axes = plt.subplots(1, 3, figsize=(17, 4.6), gridspec_kw={"width_ratios": [1, 1.3, 1.3]})
ax = axes[0]
p = sh[sh.part != "time_split"]
ax.bar(p.part, p["tỉ lệ"] * 100, color="C0")
ax.axhline(sh.loc[sh.part == "time_split", "tỉ lệ"].iloc[0] * 100, color="0.3", ls="--", lw=1)
ax.set_ylabel("% lượt thích trong test rơi vào phim mới")
ax.set_xlabel("mốc (phân vị thời gian); nét đứt = time_split")
ax.set_title("Phần popularity / item-item không với tới")
COL = {"popularity (train)": "0.75", "random": "0.55", "thể loại phổ biến": "C2",
       "Rocchio chỉ thể loại": "C0", "Rocchio + 500 tag": "C1", "Rocchio + mọi tag (rò rỉ)": "C3"}
proto = "(b) gộp 7 mốc"
for ax, names, summ, xlabel, ref in [
        (axes[1], ORDER, summary, "Recall@10 trên phim mới (CI 95%)", None),
        (axes[2], ORDER[2:], pr_summary, "thứ hạng phần trăm TB của phim mới được thích (CI 95%)", 0.5)]:
    vals = [summ[(proto, n)] for n in names]
    m = np.array([v[0] for v in vals])
    err = np.array([[v[0] - v[1] for v in vals], [v[2] - v[0] for v in vals]])
    y = np.arange(len(names))[::-1]
    if ref is None:
        bars = ax.barh(y, m, xerr=err, color=[COL[n] for n in names], capsize=3, height=0.7)
        for b, n in zip(bars, names):
            if "rò rỉ" in n:
                b.set_hatch("//")
    else:                       # trục không bắt đầu từ 0 nên vẽ điểm, không vẽ thanh
        for yi, mi, e0, e1, n in zip(y, m, err[0], err[1], names):
            ax.errorbar(mi, yi, xerr=[[e0], [e1]], fmt="o" if "rò rỉ" not in n else "D",
                        mfc=COL[n] if "rò rỉ" not in n else "white", color=COL[n], ms=8, capsize=3)
    ax.set_yticks(y, names)
    if ref is not None:
        ax.axvline(ref, color="0.3", ls="--", lw=1)
        ax.set_xlim(0.3, 0.75)
        ax.text(0.505, y[0] + 0.45, "ngẫu nhiên", fontsize=8, color="0.3")
    ax.set_xlabel(xlabel)
    ax.set_title(f"{proto}: chỉ xếp phim mới")
for ax in axes:
    ax.spines[["top", "right"]].set_visible(False)
fig.suptitle("E14: phim chưa ai đánh giá; gạch chéo / hình thoi rỗng = tag có rò rỉ, chỉ để tham chiếu")
plt.tight_layout()
plt.savefig("Figure/e14_coldstart.png", dpi=150)
plt.close(fig)
