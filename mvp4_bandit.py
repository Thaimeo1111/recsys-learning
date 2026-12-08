"""E24 (Ngày 22, kèm bandit của Ngày 23): ε-greedy, UCB, Thompson trên log (mô phỏng; ngoài slides).

Chạy: MPLBACKEND=Agg .venv/bin/python mvp4_bandit.py
Dòng lượt đến: mọi phiên (user, ngày) từ mốc thời gian 30% tới hết dữ liệu, theo thời gian. Lúc t = đầu phiên:
  - catalog = phim đã có rating đầu tiên trước t (phim "đã xuất hiện");
  - phim đã xem = phim user chấm trước t (bị loại);
  - đáp án = phim user thích (>= 4) trong [t, t + 90 ngày). Phiên không có đáp án vẫn được gợi ý (vẫn học
    được "không thích") nhưng không tính vào Recall.
Phần thưởng của một ô = 1 nếu phim trong đáp án. Phim user không chấm coi như không thích: giả định mặc định của
  đánh giá offline [L8 tr.29], nên khám phá bị phạt khi gợi ý phim user chưa từng gặp.
Hai chế độ quan sát:
  (i)  chỉ thấy phản hồi trên phim mình gợi ý (bandit thuần): p_i đóng băng ở mốc 30%;
  (ii) thấy toàn bộ log: p_i (tỉ lệ user thích) cập nhật theo mọi rating trước t, cộng phản hồi từ gợi ý.
Chính sách: greedy (ε = 0), ε-greedy ε = 0.05, 0.1, 0.2, UCB (Bayes, c = 2), Thompson; 5 seed.
Chỉ số: Recall@10 TB theo phiên (mẫu số min(P, 10)), tỉ lệ ô trúng, độ phủ, tỉ lệ ô là Long Tail (ngoài 20% phim
nhiều lượt thích nhất của toàn bộ dữ liệu [L1 tr.10]; chỉ để mô tả, chính sách không dùng), tỉ lệ ô là phim mới
(rating đầu tiên trong vòng 365 ngày trước t).
"""
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import load, rank_metrics, cluster_bootstrap, POSITIVE
from bandit import beta_prior, choose

H = 90 * 86400
POLICIES = [("greedy", "greedy", 0.0), ("ε = 0.05", "egreedy", 0.05), ("ε = 0.1", "egreedy", 0.1),
            ("ε = 0.2", "egreedy", 0.2), ("UCB", "ucb", 0.0), ("Thompson", "thompson", 0.0)]
SEEDS = (0, 1, 2, 3, 4)
ratings, movies = load()
mids = np.sort(ratings.movieId.unique())
pos = {m: j for j, m in enumerate(mids)}
r = ratings.sort_values(["timestamp", "userId", "movieId"], kind="stable").reset_index(drop=True)
r["j"] = r.movieId.map(pos)
first_seen = r.groupby("j").timestamp.min().reindex(range(len(mids))).to_numpy()
like_all = r[r.rating >= POSITIVE].groupby("j").size().reindex(range(len(mids)), fill_value=0).to_numpy()
head = np.zeros(len(mids), bool)
head[np.argsort(-like_all, kind="stable")[: int(0.2 * len(mids))]] = True
print(f"E24 Long Tail: 20% phim nhiều lượt thích nhất giữ {like_all[head].sum() / like_all.sum():.0%} lượt thích"
      f" (slide [L1 tr.10]: 74% với MovieLens 100K)")

T0 = r.timestamp.quantile(0.3)
s = r[r.timestamp >= T0].copy()
s["day"] = pd.to_datetime(s.timestamp, unit="s").dt.floor("D")
sess = s.groupby(["userId", "day"]).timestamp.min().reset_index().sort_values(["timestamp", "userId"], kind="stable")
by_user = {u: g for u, g in r.groupby("userId")}
sessions = []
for u, t in zip(sess.userId, sess.timestamp):
    g = by_user[u]
    seen = g.j[g.timestamp < t].to_numpy()
    fut = g[(g.timestamp >= t) & (g.timestamp < t + H) & (g.rating >= POSITIVE)]
    truth = set(fut.j) - set(seen)
    sessions.append((u, t, seen, truth))
n_truth = sum(1 for x in sessions if x[3])
print(f"E24 {len(sessions)} phiên từ mốc 30% ({pd.to_datetime(T0, unit='s').date()}); {n_truth} phiên có đáp án;"
      f" {len(set(sess.userId))} user")

rt = r.timestamp.to_numpy()
rj = r.j.to_numpy()
rlike = (r.rating >= POSITIVE).to_numpy()
ru = r.userId.to_numpy()


def run(policy, eps, seed, mode):
    rng = np.random.default_rng(seed)
    likes = np.zeros(len(mids))
    rated = np.zeros(len(mids), bool)
    active = set()
    ptr = 0

    def absorb(t):                                          # cập nhật đếm từ log trước t
        nonlocal ptr
        k = np.searchsorted(rt, t, side="left")
        if k > ptr:
            np.add.at(likes, rj[ptr:k][rlike[ptr:k]], 1)
            rated[rj[ptr:k]] = True
            active.update(ru[ptr:k].tolist())
            ptr = k

    absorb(T0)
    a0, b0 = beta_prior(likes / max(len(active), 1), rated)
    hits_fb = np.zeros(len(mids))
    miss_fb = np.zeros(len(mids))
    out, recs_all = [], []
    for u, t, seen, truth in sessions:
        if mode == "(ii) thấy toàn bộ log":
            absorb(t)
            a0, b0 = beta_prior(likes / max(len(active), 1), rated)
        a, b = a0 + hits_fb, b0 + miss_fb
        allowed = first_seen < t
        allowed[seen] = False
        rec = choose(policy, a, b, allowed, rng, 10, eps)
        hit = np.array([j in truth for j in rec], dtype=float)
        hits_fb[rec] += hit
        miss_fb[rec] += 1 - hit
        recs_all.append(rec)
        nw = (t - first_seen[rec] < 365 * 86400).mean() if len(rec) else np.nan
        out.append((u, len(truth), hit.sum(), len(rec), (~head[rec]).mean() if len(rec) else np.nan, nw,
                    rank_metrics(hit.astype(int).tolist(), len(truth), 10)["recall"] if truth else np.nan))
    df = pd.DataFrame(out, columns=["user", "P", "hits", "slots", "tail", "new", "recall"])
    df["coverage"] = len(np.unique(np.concatenate(recs_all)))
    return df


rows, t0 = [], time.perf_counter()
for mode in ("(i) chỉ phản hồi từ gợi ý", "(ii) thấy toàn bộ log"):
    for name, pol, eps in POLICIES:
        for seed in (SEEDS if pol in ("egreedy", "thompson") else (0,)):
            d = run(pol, eps, seed, mode)
            d["mode"], d["policy"], d["seed"], d["step"] = mode, name, seed, np.arange(len(d))
            rows.append(d)
print(f"E24 mô phỏng xong trong {time.perf_counter() - t0:.0f} s")
df = pd.concat(rows, ignore_index=True)

print("\nE24 kết quả: Recall@10 TB theo phiên (phiên có đáp án) ± độ lệch chuẩn qua seed [CI 95% bootstrap theo user,"
      " TB seed]; tỉ lệ ô trúng; độ phủ; % ô Long Tail; % ô phim mới")
summary = {}
for mode in df["mode"].unique():
    d0 = df[df["mode"] == mode]
    base = d0[(d0.policy == "greedy") & d0.recall.notna()].groupby("step").recall.mean()
    print(f"\n-- {mode}")
    for name, _, _ in POLICIES:
        d = d0[d0.policy == name]
        by_seed = d.groupby("seed").agg(recall=("recall", "mean"), hits=("hits", "sum"), slots=("slots", "sum"),
                                        cov=("coverage", "first"), tail=("tail", "mean"), new=("new", "mean"))
        hr = by_seed.hits / by_seed.slots
        per = d[d.recall.notna()].groupby(["step", "user"]).recall.mean().reset_index()
        m, lo, hi = cluster_bootstrap(per.rename(columns={"recall": "value"}))
        diff = per.set_index("step").recall - base
        dm, dlo, dhi = cluster_bootstrap(pd.DataFrame({"value": diff.to_numpy(), "user": per.user.to_numpy()}))
        summary[(mode, name)] = dict(recall=by_seed.recall.mean(), sd=by_seed.recall.std(ddof=1) if len(by_seed) > 1 else 0,
                                     lo=lo, hi=hi, hit=hr.mean(), cov=by_seed["cov"].mean(),
                                     tail=by_seed["tail"].mean(), new=by_seed["new"].mean())
        print(f"   {name:9s} recall {by_seed.recall.mean():.4f} ± {summary[(mode, name)]['sd']:.4f} [{lo:.4f}, {hi:.4f}]"
              + ("" if name == "greedy" else f" (− greedy {dm:+.4f} [{dlo:+.4f}, {dhi:+.4f}])")
              + f" | trúng {hr.mean():.4f} | phủ {by_seed['cov'].mean():.0f} | Long Tail {by_seed["tail"].mean():.1%}"
              f" | mới {by_seed["new"].mean():.1%}")

# ---------- Hình ----------
fig, axes = plt.subplots(1, 3, figsize=(18, 4.6))
COL = {"greedy": "0.3", "ε = 0.05": "C1", "ε = 0.1": "C2", "ε = 0.2": "C3", "UCB": "C0", "Thompson": "C4"}
for ax, mode in zip(axes[:2], df["mode"].unique()):
    for name, _, _ in POLICIES:
        d = df[(df["mode"] == mode) & (df.policy == name)]
        c = d.groupby("step").hits.mean().cumsum() / d.groupby("step").slots.mean().cumsum()
        ax.plot(c.index, c.values, color=COL[name], lw=2 if name in ("greedy", "Thompson") else 1.4, label=name)
    ax.set_xlabel("phiên (theo thời gian)")
    ax.set_ylabel("tỉ lệ ô trúng cộng dồn (TB seed)")
    ax.set_title(mode)
    ax.legend(frameon=False, fontsize=8)
ax = axes[2]
for mode, mk in zip(df["mode"].unique(), ("o", "s")):
    for name, _, _ in POLICIES:
        v = summary[(mode, name)]
        ax.scatter(v["tail"] * 100, v["recall"], color=COL[name], marker=mk, s=60)
        ax.annotate(name, (v["tail"] * 100, v["recall"]), fontsize=7, xytext=(4, 3), textcoords="offset points")
ax.set_xlabel("% ô gợi ý là Long Tail [L1 tr.10]")
ax.set_ylabel("Recall@10 TB theo phiên")
ax.set_title("Đánh đổi (tròn: chế độ i; vuông: chế độ ii)")
for ax in axes:
    ax.spines[["top", "right"]].set_visible(False)
fig.suptitle("E24: ε-greedy, UCB, Thompson trên log (mô phỏng offline; phim user không chấm coi là không thích)")
plt.tight_layout()
plt.savefig("Figure/e24_bandit.png", dpi=150)
plt.close(fig)
