"""E8 (bổ sung): gộp điểm của nhiều mốc thời gian để có nhiều lượt chấm user hơn.

Chạy: MPLBACKEND=Agg .venv/bin/python e8_pooled.py

Mốc ở phân vị 30%, 40%, ..., 90% số rating (sắp theo thời gian). Ở mỗi mốc:
  train = mọi rating trước mốc; test = 10% rating ngay sau mốc (đến mốc kế tiếp).
Các test KHÔNG chồng nhau, nên mỗi rating được chấm đúng một lần.
Gộp điểm từng user ở mọi mốc; một user có thể xuất hiện ở nhiều mốc, nên khoảng tin cậy
95% dùng bootstrap theo user (common.cluster_bootstrap). Bộ lọc `not in seen` bật.
Hệ thống: baselines.standard_systems (popularity, Bayes m = 100, khung 12 tháng, random 5 seed).
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import load, evaluate, cluster_bootstrap, HIST_BINS, HIST_LABELS
from baselines import standard_systems, make_random

QS = [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
STEP = 0.1
SEEDS = [42, 43, 44, 45, 46]
SYSTEMS = ["popularity", "bayes m=100", "khung 12 tháng", "random"]


def per_user(res, name, window, train):
    hist = train.groupby("userId").size()
    return pd.DataFrame({"window": window, "system": name, "user": res["users"],
                         "recall": res["recalls"], "ndcg": res["ndcgs"],
                         "hist": hist.loc[res["users"]].to_numpy()})


ratings, _ = load()
ts = ratings.timestamp
rows, info = [], []
for q in QS:
    lo, hi = ts.quantile(q), ts.quantile(min(q + STEP, 1.0))
    train = ratings[ts < lo]
    test = ratings[(ts >= lo) & (ts < hi)] if q + STEP < 1.0 - 1e-9 else ratings[ts >= lo]
    label = f"{q:.0%}"
    systems = standard_systems(train)
    for name in SYSTEMS[:-1]:
        res = evaluate(systems[name], train, test)
        rows.append(per_user(res, name, label, train))
    rand_runs = [evaluate(make_random(train, s), train, test) for s in SEEDS]
    r = per_user(rand_runs[0], "random", label, train)
    r["recall"] = np.mean([x["recalls"] for x in rand_runs], axis=0)   # TB 5 seed cho mỗi user
    r["ndcg"] = np.mean([x["ndcgs"] for x in rand_runs], axis=0)
    rows.append(r)
    info.append({"mốc": label,
                 "test từ": pd.to_datetime(lo, unit="s").strftime("%Y-%m-%d"),
                 "test đến": pd.to_datetime(test.timestamp.max(), unit="s").strftime("%Y-%m-%d"),
                 "train": len(train), "test": len(test),
                 "user chấm": res["users_evaluated"], "cold start": res["users_skipped_cold"]})

df = pd.concat(rows, ignore_index=True)
info = pd.DataFrame(info)
pd.set_option("display.width", 250)
print("E8 các cửa sổ test (không chồng nhau)")
print(info.to_string(index=False))
n_obs = len(df[df.system == "popularity"])
n_users = df[df.system == "popularity"].user.nunique()
print(f"E8 tổng: {n_obs} lượt chấm (user × mốc), {n_users} user khác nhau")

print("\nE8 Recall@10 từng mốc")
print(df.pivot_table(index="window", columns="system", values="recall", sort=False)[SYSTEMS]
      .to_string(float_format=lambda x: f"{x:.4f}"))

print("\nE8 gộp mọi mốc: trung bình [khoảng tin cậy 95%, bootstrap theo user]")
pooled = {}
for metric in ["recall", "ndcg"]:
    for name in SYSTEMS:
        d = df[df.system == name].rename(columns={metric: "value"})
        pooled[(metric, name)] = m, lo, hi = cluster_bootstrap(d)
        print(f"   {metric:6s} {name:15s} {m:.4f} [{lo:.4f}, {hi:.4f}]")

print("\nE8 so từng cặp với popularity (cùng user, cùng mốc): chênh lệch Recall@10")
base = df[df.system == "popularity"].set_index(["window", "user"])
for name in SYSTEMS[1:]:
    other = df[df.system == name].set_index(["window", "user"])
    diff = (other.recall - base.recall).rename("value").reset_index()
    m, lo, hi = cluster_bootstrap(diff)
    win, tie, lose = (diff.value > 0).sum(), (diff.value == 0).sum(), (diff.value < 0).sum()
    print(f"   {name:15s} - popularity = {m:+.4f} [{lo:+.4f}, {hi:+.4f}]"
          f" | hơn {win}, bằng {tie}, kém {lose} / {len(diff)}")

print("\nE8 gộp theo nhóm độ dài lịch sử (Recall@10, [CI 95%], số lượt chấm)")
df["group"] = pd.cut(df["hist"], HIST_BINS, labels=HIST_LABELS, right=False)
grp_tab = {}
for name in SYSTEMS:
    for lab in HIST_LABELS:
        d = df[(df.system == name) & (df.group == lab)].rename(columns={"recall": "value"})
        if len(d):
            grp_tab[(name, lab)] = (*cluster_bootstrap(d), len(d))
            m, lo, hi, n = grp_tab[(name, lab)]
            print(f"   {name:15s} {lab:12s} {m:.4f} [{lo:.4f}, {hi:.4f}] ({n} lượt, {d.user.nunique()} user)")

# --- Hình: Recall@10 gộp theo nhóm, 4 hệ thống, có CI ---
fig, ax = plt.subplots(figsize=(9, 4.2))
x = np.arange(len(HIST_LABELS))
w = 0.2
for i, name in enumerate(SYSTEMS):
    vals = [grp_tab[(name, lab)] for lab in HIST_LABELS]
    m = np.array([v[0] for v in vals])
    err = np.array([[v[0] - v[1] for v in vals], [v[2] - v[0] for v in vals]])
    ax.bar(x + (i - 1.5) * w, m, w - 0.03, yerr=err, capsize=3, color=f"C{i}", label=name)
ns = [grp_tab[("popularity", lab)][3] for lab in HIST_LABELS]
ax.set_xticks(x, [f"{lab}\n({n} lượt chấm)" for lab, n in zip(HIST_LABELS, ns)])
ax.set_xlabel("số phim user đã chấm trong train")
ax.set_ylabel("Recall@10 (gộp 7 mốc)")
ax.set_title("E8: gộp 7 mốc 30% đến 90%, thanh lỗi = CI 95% bootstrap theo user")
ax.grid(axis="y", alpha=0.3)
ax.spines[["top", "right"]].set_visible(False)
ax.legend(fontsize=8, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.22), frameon=False)
plt.tight_layout()
plt.savefig("Figure/e8_pooled_by_group.png", dpi=150)
plt.close(fig)
