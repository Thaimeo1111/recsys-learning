"""E16 (Ngày 13b): ablation đặc trưng mới cho content-based (ngoài slides ở phần nguồn ngoài).

Chạy: MPLBACKEND=Agg .venv/bin/python mvp1_features.py   (cần data/imdb/title.crew.tsv.gz, title.ratings.tsv.gz)

Biến thể nội dung (Rocchio γ = 0 [L4 tr.18], TF-IDF [L4 tr.9 đến 12]; thuật ngữ thêm có ở < 2 phim bị bỏ [L4 tr.25]):
  V0 chỉ thể loại (baseline Ngày 12); V1 + thập kỷ; V2 + đạo diễn; V3 + biên kịch; V4 + thập kỷ + đạo diễn + biên kịch.
Độ mới (ngoài slides): trọng số w = 2^(−tuổi/10), tuổi = năm lúc gợi ý − năm phát hành (≥ 0); τ = 10 năm chọn trước.
  P "độ mới" (không cá nhân hóa): xếp theo w; V4 × độ mới: điểm = cosine · w.
Tham chiếu CÓ RÒ RỈ: "IMDb lượt vote" (không cá nhân hóa) = số vote IMDb tổng hợp đến 2026.
Hai đánh giá:
  (A) toàn bộ user, cách chấm (c) từng user không rò rỉ (E9 ii, E12): ứng viên = phim có rating trước t_u;
      và (b) gộp 7 mốc. So với popularity cùng thời điểm.
  (B) phim chưa ai đánh giá (E14), (b) gộp 7 mốc: Recall@10, NDCG@10, thứ hạng phần trăm (0.5 = ngẫu nhiên).
Độ phủ: tỉ lệ phim có đặc trưng (toàn bộ phim, phim mới).
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import load, evaluate, per_user_time_split, rolling_windows, cluster_bootstrap, POSITIVE
from baselines import popularity_ranking, make_recommender
from content import ContentModel, rocchio_profile
from features import movie_years, decade_terms, imdb_crew_terms, imdb_ratings

ratings, movies = load()
years = movie_years(movies)
dec = decade_terms(movies)
crew = imdb_crew_terms()
dirs, wris = crew[crew.term.str.startswith("d:")], crew[crew.term.str.startswith("w:")]
imdb = imdb_ratings().set_index("movieId")
TAU = 10.0

# ---------- Kiểm tay ----------
title = movies.set_index("movieId").title
assert years[1] == 1995 and years[858] == 1972
for a, b in [(858, 1221), (1, 3114)]:            # Godfather 1–2, Toy Story 1–2
    da, db = set(dirs[dirs.movieId == a].term), set(dirs[dirs.movieId == b].term)
    assert da & db, (a, b)
    print(f"E16 kiểm tay: {title[a]} và {title[b]} chung đạo diễn {sorted(da & db)}")

VARIANTS = {"V0 chỉ thể loại": None, "V1 + thập kỷ": dec, "V2 + đạo diễn": dirs,
            "V3 + biên kịch": wris, "V4 + thập kỷ + đạo diễn + biên kịch": pd.concat([dec, dirs, wris])}
models = {name: ContentModel(movies, use_tags=False, extra_terms=ex) for name, ex in VARIANTS.items()}
for name, mdl in models.items():
    print(f"   {name:38s} số thuật ngữ {len(mdl.terms)}")

# ---------- Độ phủ ----------
mids = movies.movieId.to_numpy()


def coverage(prefix_df, ids):
    kept = models["V4 + thập kỷ + đạo diễn + biên kịch"].terms
    s = set(prefix_df[prefix_df.term.isin(set(kept))].movieId)
    return np.mean([m in s for m in ids])


def report_coverage(ids, label):
    print(f"   {label}: năm {years.reindex(ids).notna().mean():.1%}; đạo diễn (sau bỏ hiếm)"
          f" {coverage(dirs, ids):.1%}; biên kịch {coverage(wris, ids):.1%};"
          f" có dòng IMDb crew {np.isin(ids, crew.movieId.unique()).mean():.1%};"
          f" có IMDb vote {np.isin(ids, imdb.index).mean():.1%}")


print("\nE16 độ phủ đặc trưng")
report_coverage(mids, f"mọi phim ({len(mids)})")
M4 = models["V4 + thập kỷ + đạo diễn + biên kịch"]
NV = np.log1p(imdb.numVotes.reindex(mids).fillna(0).to_numpy())


def recency(year_now):
    age = np.clip(year_now - years.reindex(mids).to_numpy(), 0, None)
    return np.where(np.isnan(age), 0.0, 2.0 ** (-age / TAU))


def make_sys(kind, train, mask_fn, year_fn, fallback_fn):
    """kind: tên biến thể Rocchio, 'độ mới', 'V4 × độ mới' hoặc 'IMDb lượt vote (rò rỉ)'."""
    pos = train[train.rating >= POSITIVE].groupby("userId").movieId.apply(list).to_dict()

    def rec(u, seen, k):
        if kind == "độ mới":
            s = recency(year_fn(u))
        elif kind == "IMDb lượt vote (rò rỉ)":
            s = NV.copy()
        else:
            mdl = M4 if kind == "V4 × độ mới" else models[kind]
            lk = [mdl.index[m] for m in pos.get(u, []) if m in mdl.index]
            q = rocchio_profile(mdl.X, lk)
            s = (mdl.X @ q).astype(np.float64)
            if not s.any():
                fb = fallback_fn(u)
                return [m for m in fb if m not in seen][:k]
            if kind == "V4 × độ mới":
                s = s * recency(year_fn(u))
        s = s.copy()
        s[~mask_fn(u)] = -np.inf
        out = []
        for i in np.argsort(-s, kind="stable"):
            if not np.isfinite(s[i]):
                break
            if mids[i] not in seen:
                out.append(int(mids[i]))
                if len(out) == k:
                    break
        return out
    return rec


SYSTEMS = list(VARIANTS) + ["độ mới", "V4 × độ mới", "IMDb lượt vote (rò rỉ)"]
first_seen = ratings.groupby("movieId").timestamp.min().reindex(mids).fillna(np.inf).to_numpy()


def year_of(ts):
    return pd.to_datetime(ts, unit="s").year


def frame(res, name, part, proto):
    return pd.DataFrame({"system": name, "part": part, "user": res["users"], "recall": res["recalls"],
                         "ndcg": res["ndcgs"], "protocol": proto})


rows = []
# ---------- (A) toàn bộ user ----------
# (c) từng user không rò rỉ
tr9, te9 = per_user_time_split(ratings)
t_u = te9.groupby("userId").timestamp.min()
likes = ratings[ratings.rating >= POSITIVE].sort_values("timestamp", kind="stable")
lt = likes.timestamp.to_numpy()
pop_cache = {}


def asof_pop(u):
    t = t_u[u]
    if t not in pop_cache:
        pop_cache[t] = likes.iloc[: np.searchsorted(lt, t, side="left")].movieId.value_counts().index.tolist()
    return pop_cache[t]


mask_c = lambda u: first_seen < t_u[u]
yr_c = lambda u: year_of(t_u[u])
sys_c = {"popularity": lambda u, seen, k: [m for m in asof_pop(u) if m not in seen][:k]}
sys_c.update({n: make_sys(n, tr9, mask_c, yr_c, asof_pop) for n in SYSTEMS})
for name, fn in sys_c.items():
    rows.append(frame(evaluate(fn, tr9, te9), name, "", "(A) toàn bộ, (c) từng user"))
# (b) gộp 7 mốc
windows = rolling_windows(ratings)
for lab, a, b in windows:
    cut = b.timestamp.min()
    fb = popularity_ranking(a)
    sys_b = {"popularity": make_recommender(fb)}
    sys_b.update({n: make_sys(n, a, lambda u, c=cut: first_seen < c, lambda u, c=cut: year_of(c),
                              lambda u, f=fb: f) for n in SYSTEMS})
    for name, fn in sys_b.items():
        rows.append(frame(evaluate(fn, a, b), name, lab, "(A) toàn bộ, (b) gộp 7 mốc"))

# ---------- (B) phim chưa ai đánh giá, (b) gộp 7 mốc ----------
pr_rows, new_all = [], set()
for lab, a, b in windows:
    cut = b.timestamp.min()
    new = sorted(set(b.movieId) - set(a.movieId))
    new_all |= set(new)
    is_new = np.isin(mids, new)
    b_new = b[b.movieId.isin(new)]
    fb = [m for m in popularity_ranking(a)]          # chỉ dùng khi hồ sơ rỗng; lọc theo mask ở dưới
    sysn = {n: make_sys(n, a, lambda u, x=is_new: x, lambda u, c=cut: year_of(c),
                        lambda u, n_=new: n_) for n in SYSTEMS}
    for s in range(5):
        rng = np.random.default_rng(s)
        sysn[f"random seed {s}"] = (lambda r: (lambda u, seen, k: r.choice(
            [m for m in new if m not in seen], min(k, len(new)), replace=False).tolist()))(rng)
    for name, fn in sysn.items():
        rows.append(frame(evaluate(fn, a, b_new), name, lab, "(B) phim mới, (b) gộp 7 mốc"))
    # thứ hạng phần trăm
    pos = a[a.rating >= POSITIVE].groupby("userId").movieId.apply(list)
    truth = b_new[b_new.rating >= POSITIVE].groupby("userId").movieId.apply(list)
    idx_new = np.flatnonzero(is_new)
    train_users = set(a.userId)
    for u, rel in truth.items():
        if u not in train_users:
            continue
        is_rel = np.isin(mids[idx_new], rel)
        rcy = recency(year_of(cut))[idx_new]
        scores = {"độ mới": rcy, "IMDb lượt vote (rò rỉ)": NV[idx_new]}
        for n in VARIANTS:
            mdl = models[n]
            q = rocchio_profile(mdl.X, [mdl.index[m] for m in pos.get(u, []) if m in mdl.index])
            scores[n] = mdl.X[idx_new] @ q
        scores["V4 × độ mới"] = scores["V4 + thập kỷ + đạo diễn + biên kịch"] * rcy
        for n, sc in scores.items():
            srt = np.sort(sc)
            lo, hi = np.searchsorted(srt, sc[is_rel], "left"), np.searchsorted(srt, sc[is_rel], "right")
            pct = (lo + 0.5 * (hi - lo) - 0.5) / (len(sc) - 1)
            pr_rows.append({"part": lab, "user": u, "system": n, "value": pct.mean()})

report_coverage(np.array(sorted(new_all)), f"phim mới gộp 7 mốc ({len(new_all)})")

df = pd.concat(rows, ignore_index=True)
rnd = df[df.system.str.startswith("random")]
seed_means = rnd.groupby("system").recall.mean()
rnd_user = rnd.groupby(["part", "user", "protocol"])[["recall", "ndcg"]].mean().reset_index().assign(system="random")
df = pd.concat([df[~df.system.str.startswith("random")], rnd_user], ignore_index=True)
pr = pd.DataFrame(pr_rows)

summary = {}
for proto in df.protocol.unique():
    d0 = df[df.protocol == proto]
    ref = "popularity" if proto.startswith("(A)") else "V0 chỉ thể loại"
    base = d0[d0.system == ref].set_index(["part", "user"]).recall
    print(f"\n-- {proto}: {d0[d0.system == ref].shape[0]} lượt chấm, {d0[d0.system == ref].user.nunique()} user;"
          f" chênh so với {ref}")
    if proto.startswith("(B)"):
        print(f"   random 5 seed: {seed_means.mean():.4f} ± {seed_means.std(ddof=1):.4f}")
    names = (["popularity"] if proto.startswith("(A)") else ["random"]) + SYSTEMS
    for name in names:
        d = d0[d0.system == name]
        m, lo, hi = cluster_bootstrap(d.rename(columns={"recall": "value"}))
        dm, dlo, dhi = cluster_bootstrap((d.set_index(["part", "user"]).recall - base).rename("value").reset_index())
        summary[(proto, name)] = (m, lo, hi)
        extra = ""
        if proto.startswith("(A)") and name not in ("popularity", "V0 chỉ thể loại"):
            b0 = d0[d0.system == "V0 chỉ thể loại"].set_index(["part", "user"]).recall
            em, elo, ehi = cluster_bootstrap((d.set_index(["part", "user"]).recall - b0).rename("value").reset_index())
            extra = f" | − V0 {em:+.4f} [{elo:+.4f}, {ehi:+.4f}]"
        print(f"   {name:38s} recall {m:.4f} [{lo:.4f}, {hi:.4f}]  ndcg {d.ndcg.mean():.4f}"
              + ("" if name == ref else f" | chênh {dm:+.4f} [{dlo:+.4f}, {dhi:+.4f}]") + extra)

print("\n-- (B) thứ hạng phần trăm TB của phim mới được thích (0.5 = ngẫu nhiên); chênh so với V0")
base = pr[pr.system == "V0 chỉ thể loại"].set_index(["part", "user"]).value
for name in SYSTEMS:
    d = pr[pr.system == name]
    m, lo, hi = cluster_bootstrap(d)
    dm, dlo, dhi = cluster_bootstrap((d.set_index(["part", "user"]).value - base).rename("value").reset_index())
    summary[("pct", name)] = (m, lo, hi)
    print(f"   {name:38s} {m:.3f} [{lo:.3f}, {hi:.3f}]"
          + ("" if name == "V0 chỉ thể loại" else f" | chênh {dm:+.3f} [{dlo:+.3f}, {dhi:+.3f}]"))

# ---------- Hình ----------
fig, axes = plt.subplots(1, 3, figsize=(21, 4.8))
COL = {n: f"C{i}" for i, n in enumerate(SYSTEMS)}
COL.update({"popularity": "0.55", "random": "0.55"})
panels = [("(A) toàn bộ, (c) từng user", ["popularity"] + SYSTEMS, "Recall@10, toàn bộ user, (c)"),
          ("(B) phim mới, (b) gộp 7 mốc", ["random"] + SYSTEMS, "Recall@10 trên phim mới, (b)"),
          ("pct", SYSTEMS, "thứ hạng % phim mới được thích, (b)")]
for ax, (key, names, xl) in zip(axes, panels):
    vals = [summary[(key, n)] for n in names]
    m = np.array([v[0] for v in vals])
    err = np.array([[v[0] - v[1] for v in vals], [v[2] - v[0] for v in vals]])
    y = np.arange(len(names))[::-1]
    for yi, mi, e0, e1, n in zip(y, m, err[0], err[1], names):
        leak = "rò rỉ" in n
        if key == "pct":
            ax.errorbar(mi, yi, xerr=[[e0], [e1]], fmt="D" if leak else "o", color=COL[n],
                        mfc="white" if leak else COL[n], ms=8, capsize=3)
        else:
            ax.barh(yi, mi, xerr=[[e0], [e1]], color=COL[n], capsize=2, height=0.7,
                    hatch="//" if leak else None)
    if key == "pct":
        ax.axvline(0.5, color="0.3", ls="--", lw=1)
    ax.set_yticks(y, names)
    ax.set_xlabel(xl + " (CI 95%)")
    ax.spines[["top", "right"]].set_visible(False)
axes[2].set_title("nét đứt = ngẫu nhiên")
fig.suptitle("E16: ablation đặc trưng mới; gạch chéo / hình thoi rỗng = IMDb lượt vote, có rò rỉ, chỉ tham chiếu")
plt.tight_layout()
plt.savefig("Figure/e16_features.png", dpi=150)
plt.close(fig)
