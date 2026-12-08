"""E9 (bổ sung): chia theo thời gian riêng cho từng user.

Chạy: MPLBACKEND=Agg .venv/bin/python e9_per_user.py

Mỗi user: sắp rating của họ theo thời gian, 20% rating cuối (làm tròn, ít nhất 1) vào test,
phần còn lại vào train. Gần như mọi user đều được chấm (không còn cold start hàng loạt).
Hai biến thể dựng hệ thống:
- (i)  "có rò rỉ":   xếp hạng từ train gộp của mọi user. Train này chứa cả rating của người khác
                     xảy ra SAU thời điểm test của user đang xét (dùng tương lai, như E5).
- (ii) "không rò rỉ": với mỗi user u, xếp hạng chỉ từ mọi rating có timestamp < t_u
                     (t_u = rating test đầu tiên của u), tức đúng những gì hệ thống biết lúc đó.
Bộ lọc `not in seen` bật (seen = train của chính user). Hệ thống: baselines.standard_systems.
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import (load, evaluate, by_history_group, cluster_bootstrap, HIST_LABELS,
                    per_user_time_split)
from baselines import standard_systems, make_random

TEST_FRAC = 0.2
SEEDS = [42, 43, 44, 45, 46]
SYSTEMS = ["popularity", "bayes m=100", "khung 12 tháng", "random"]


ratings, _ = load()
train, test = per_user_time_split(ratings)
t_u = test.groupby("userId").timestamp.min()
print(f"E9 train {len(train)}, test {len(test)} dòng; {test.userId.nunique()} user có test")
yrs = pd.to_datetime(t_u, unit="s").dt.year
print(f"E9 năm bắt đầu test của user: từ {yrs.min()} đến {yrs.max()}, trung vị {int(yrs.median())}")
later = ratings.merge(t_u.rename("t_u"), left_on="userId", right_index=True, how="left")
leak = [(train.timestamp >= t).mean() for t in t_u]
print(f"E9 (i): TB {np.mean(leak):.1%} dòng của train gộp xảy ra sau t_u của user đang xét")

results = {}
# --- (i) có rò rỉ: một bộ hệ thống từ train gộp ---
sys_i = standard_systems(train)
for name in SYSTEMS[:-1]:
    results[("i", name)] = [evaluate(sys_i[name], train, test)]
results[("i", "random")] = [evaluate(make_random(train, s), train, test) for s in SEEDS]

# --- (ii) không rò rỉ: mỗi user một bộ hệ thống từ dữ liệu trước t_u ---
ts_sorted = ratings.sort_values("timestamp", kind="stable")
ts_arr = ts_sorted.timestamp.to_numpy()
per_user_sys = {}
for u, t in t_u.items():
    asof = ts_sorted.iloc[: np.searchsorted(ts_arr, t, side="left")]
    per_user_sys[u] = (standard_systems(asof),
                       [make_random(asof, s * 100000 + int(u)) for s in SEEDS])


def per_user_fn(name, seed_idx=None):
    def rec(u, seen, k):
        sysd, rands = per_user_sys[u]
        return (rands[seed_idx] if name == "random" else sysd[name])(u, seen, k)
    return rec


for name in SYSTEMS[:-1]:
    results[("ii", name)] = [evaluate(per_user_fn(name), train, test)]
results[("ii", "random")] = [evaluate(per_user_fn("random", i), train, test) for i in range(len(SEEDS))]

first = results[("ii", "popularity")][0]
print(f"E9 user được chấm {first['users_evaluated']}, cold start {first['users_skipped_cold']}")


def user_frame(runs):
    return pd.DataFrame({"user": runs[0]["users"],
                         "recall": np.mean([r["recalls"] for r in runs], axis=0),
                         "ndcg": np.mean([r["ndcgs"] for r in runs], axis=0)})


print("\nE9 điểm chung: trung bình [CI 95% bootstrap theo user]  (random: TB 5 seed mỗi user)")
for var in ["i", "ii"]:
    for name in SYSTEMS:
        f = user_frame(results[(var, name)])
        cells = []
        for metric in ["recall", "ndcg"]:
            m, lo, hi = cluster_bootstrap(f.rename(columns={metric: "value"}))
            cells.append(f"{metric} {m:.4f} [{lo:.4f}, {hi:.4f}]")
        extra = "  ".join(f"{k} {np.mean([r[k] for r in results[(var, name)]]):.4f}"
                          for k in ["mrr@k", "map@k"])
        print(f"   ({var:2s}) {name:15s} " + "  ".join(cells) + "  " + extra)

print("\nE9 chênh Recall@10 so với popularity (cùng user)")
for var in ["i", "ii"]:
    base = user_frame(results[(var, "popularity")]).set_index("user").recall
    for name in SYSTEMS[1:]:
        other = user_frame(results[(var, name)]).set_index("user").recall
        d = (other - base).rename("value").reset_index()
        m, lo, hi = cluster_bootstrap(d)
        print(f"   ({var:2s}) {name:15s} - popularity = {m:+.4f} [{lo:+.4f}, {hi:+.4f}]"
              f" | hơn {(d.value > 0).sum()}, bằng {(d.value == 0).sum()}, kém {(d.value < 0).sum()}")
for name in SYSTEMS[:-1]:
    a = user_frame(results[("i", name)]).set_index("user").recall
    b = user_frame(results[("ii", name)]).set_index("user").recall
    d = (a - b).rename("value").reset_index()
    m, lo, hi = cluster_bootstrap(d)
    print(f"   rò rỉ (i) - (ii), {name:15s}: {m:+.4f} [{lo:+.4f}, {hi:+.4f}]")

print("\nE9 theo nhóm độ dài lịch sử, biến thể (ii) không rò rỉ: Recall@10 [CI 95%] (số user)")
grp = {}
for name in SYSTEMS:
    f = user_frame(results[("ii", name)])
    hist = train.groupby("userId").size()
    f["group"] = pd.cut(hist.loc[f.user].to_numpy(), [0, 50, 200, np.inf], labels=HIST_LABELS,
                        right=False)
    for lab in HIST_LABELS:
        d = f[f.group == lab].rename(columns={"recall": "value"})
        grp[(name, lab)] = (*cluster_bootstrap(d), len(d))
        m, lo, hi, n = grp[(name, lab)]
        print(f"   {name:15s} {lab:12s} {m:.4f} [{lo:.4f}, {hi:.4f}] ({n})")
g_i = by_history_group(results[("i", "popularity")][0], train)
print("E9 popularity theo nhóm, biến thể (i): " + "; ".join(
    f"{lab} {g_i.loc[lab, 'recall']:.4f} ({g_i.loc[lab, 'users']:.0f})" for lab in HIST_LABELS))
print("E9 TB số phim thích trong test (P_u) theo nhóm: " + "; ".join(
    f"{lab} {g_i.loc[lab, 'n_rel']:.1f}" for lab in HIST_LABELS))

# --- Hình: Recall@10 theo nhóm, (ii) không rò rỉ, 4 hệ thống, CI ---
fig, ax = plt.subplots(figsize=(9, 4.2))
x = np.arange(len(HIST_LABELS))
w = 0.2
for i, name in enumerate(SYSTEMS):
    vals = [grp[(name, lab)] for lab in HIST_LABELS]
    m = np.array([v[0] for v in vals])
    err = np.array([[v[0] - v[1] for v in vals], [v[2] - v[0] for v in vals]])
    ax.bar(x + (i - 1.5) * w, m, w - 0.03, yerr=err, capsize=3, color=f"C{i}", label=name)
ns = [grp[("popularity", lab)][3] for lab in HIST_LABELS]
ax.set_xticks(x, [f"{lab}\n({n} user)" for lab, n in zip(HIST_LABELS, ns)])
ax.set_xlabel("số phim user đã chấm trong train")
ax.set_ylabel("Recall@10")
ax.set_title("E9: chia theo thời gian từng user, không rò rỉ; thanh lỗi = CI 95%")
ax.grid(axis="y", alpha=0.3)
ax.spines[["top", "right"]].set_visible(False)
ax.legend(fontsize=8, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.22), frameon=False)
plt.tight_layout()
plt.savefig("Figure/e9_per_user_by_group.png", dpi=150)
plt.close(fig)
