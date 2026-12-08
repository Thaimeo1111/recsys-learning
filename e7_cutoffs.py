"""E7 (bổ sung sau Ngày 9): dời mốc thời gian chia train/test.

Chạy: MPLBACKEND=Agg .venv/bin/python e7_cutoffs.py

Hai cách chọn mốc:
- "phân vị": mốc ở 50%, 60%, 70%, 80%, 90% số rating (sắp theo thời gian); 80% = time_split.
- "năm":     mốc ở 01/01 của 2000, 2004, 2008, 2012, 2016.
Hai kiểu test ở mỗi mốc (train luôn = mọi rating trước mốc):
- A (tỉ lệ đổi):  test = mọi rating từ mốc trở đi.
- B (giữ 80/20):  test = |train|/4 rating đầu tiên từ mốc trở đi; nếu không đủ thì lấy hết và
                  ghi tỉ lệ thật.
Bốn hệ thống từ baselines.standard_systems: popularity, Bayes m = 100, khung 12 tháng,
random (5 seed 42..46). Bộ lọc `not in seen` bật. Báo điểm chung và theo nhóm độ dài lịch sử.
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import load, evaluate, by_history_group, HIST_LABELS
from baselines import standard_systems, make_random

SEEDS = [42, 43, 44, 45, 46]
QUANTILES = [0.5, 0.6, 0.7, 0.8, 0.9]
YEARS = [2000, 2004, 2008, 2012, 2016]
SYSTEMS = ["popularity", "bayes m=100", "khung 12 tháng", "random"]
KEYS = ["recall@k", "ndcg@k", "mrr@k", "map@k"]


def split_at(ratings, cutoff_ts, kind):
    """Chia tại mốc cutoff_ts (giây). kind 'A' hoặc 'B' như mô tả ở đầu file."""
    train = ratings[ratings.timestamp < cutoff_ts]
    after = ratings[ratings.timestamp >= cutoff_ts].sort_values("timestamp", kind="stable")
    test = after if kind == "A" else after.iloc[: len(train) // 4]
    return train, test


def run_cutoff(train, test):
    """Điểm chung và theo nhóm cho 4 hệ thống; random lấy trung bình 5 seed."""
    systems = standard_systems(train)
    rows, groups = [], []
    for name in SYSTEMS:
        if name == "random":
            runs = [evaluate(make_random(train, s), train, test) for s in SEEDS]
        else:
            runs = [evaluate(systems[name], train, test)]
        row = {"system": name, "users": runs[0]["users_evaluated"],
               "cold": runs[0]["users_skipped_cold"]}
        for k in KEYS:
            row[k] = np.mean([r[k] for r in runs])
            row[k + "_std"] = np.std([r[k] for r in runs])
        rows.append(row)
        g = pd.concat([by_history_group(r, train) for r in runs]).groupby(level=0, observed=False).mean()
        g = g.reindex(HIST_LABELS).reset_index(names="group")
        g["system"] = name
        groups.append(g)
    return rows, pd.concat(groups)


ratings, _ = load()
ts = ratings.timestamp
cutoffs = ([("phân vị", f"{q:.0%}", ts.quantile(q)) for q in QUANTILES]
           + [("năm", str(y), pd.Timestamp(f"{y}-01-01").timestamp()) for y in YEARS])

all_rows, all_groups = [], []
for unit, label, cut in cutoffs:
    for kind in ["A", "B"]:
        train, test = split_at(ratings, cut, kind)
        date = pd.to_datetime(cut, unit="s").strftime("%Y-%m-%d")
        info = {"đơn vị": unit, "mốc": label, "ngày": date, "kiểu": kind,
                "train": len(train), "test": len(test),
                "test/train": len(test) / len(train),
                "test đến": pd.to_datetime(test.timestamp.max(), unit="s").strftime("%Y-%m-%d")}
        rows, groups = run_cutoff(train, test)
        all_rows += [{**info, **r} for r in rows]
        groups = groups.assign(**{k: info[k] for k in ["đơn vị", "mốc", "kiểu"]})
        all_groups.append(groups)

res = pd.DataFrame(all_rows)
grp = pd.concat(all_groups)
pd.set_option("display.width", 250)
pd.set_option("display.max_rows", 500)

print("E7 kích thước mỗi cách chia")
sizes = res.drop_duplicates(["đơn vị", "mốc", "kiểu"])
print(sizes[["đơn vị", "mốc", "ngày", "kiểu", "train", "test", "test/train", "test đến",
             "users", "cold"]].to_string(index=False, float_format=lambda x: f"{x:.3f}"))

print("\nE7 điểm chung (random: trung bình ± độ lệch chuẩn 5 seed)")
for kind in ["A", "B"]:
    for metric in ["recall@k", "ndcg@k"]:
        tab = res[res["kiểu"] == kind].pivot_table(index=["đơn vị", "mốc"], columns="system",
                                                   values=metric, sort=False)[SYSTEMS]
        print(f"\n-- kiểu {kind}, {metric}")
        print(tab.to_string(float_format=lambda x: f"{x:.4f}"))
rs = res[res.system == "random"][["đơn vị", "mốc", "kiểu", "recall@k_std"]]
print(f"\nE7 random: độ lệch chuẩn Recall@10 giữa 5 seed từ {rs['recall@k_std'].min():.4f}"
      f" đến {rs['recall@k_std'].max():.4f}")
print("\nE7 MRR@10 / MAP@10 (kiểu A)")
print(res[res["kiểu"] == "A"].pivot_table(index=["đơn vị", "mốc"], columns="system",
      values=["mrr@k", "map@k"], sort=False).to_string(float_format=lambda x: f"{x:.4f}"))

# Hệ thống tốt nhất ở từng mốc (Recall@10)
best = res.loc[res.groupby(["đơn vị", "mốc", "kiểu"], sort=False)["recall@k"].idxmax()]
print("\nE7 hệ thống có Recall@10 cao nhất ở từng mốc")
print(best[["đơn vị", "mốc", "kiểu", "system", "recall@k"]].to_string(index=False))

print("\nE7 theo nhóm độ dài lịch sử: Recall@10 (số user trong ngoặc)")
for kind in ["A", "B"]:
    g = grp[grp["kiểu"] == kind]
    cell = g.assign(v=[f"{r:.3f} ({u:.0f})" for r, u in zip(g.recall, g.users)])
    tab = cell.pivot_table(index=["đơn vị", "mốc", "group"], columns="system", values="v",
                           aggfunc="first", sort=False)[SYSTEMS]
    print(f"\n-- kiểu {kind}")
    print(tab.to_string())

# Nhóm popularity phục vụ kém nhất ở từng mốc (chỉ xét nhóm có >= 5 user)
pg = grp[(grp.system == "popularity") & (grp.users >= 5)]
worst = pg.sort_values("recall").groupby(["đơn vị", "mốc", "kiểu"], sort=False).head(1)
print("\nE7 nhóm popularity kém nhất ở từng mốc (nhóm >= 5 user)")
print(worst.sort_values(["đơn vị", "kiểu", "mốc"])[["đơn vị", "mốc", "kiểu", "group", "users", "recall"]]
      .to_string(index=False, float_format=lambda x: f"{x:.4f}"))

# --- Hình 1, 2: Recall@10 theo mốc, 4 hệ thống, hai kiểu ---
for unit, fname in [("phân vị", "e7_cutoff_quantile.png"), ("năm", "e7_cutoff_year.png")]:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharey=True)
    for ax, kind in zip(axes, ["A", "B"]):
        d = res[(res["đơn vị"] == unit) & (res["kiểu"] == kind)]
        labels = d.drop_duplicates("mốc")
        x = np.arange(len(labels))
        for i, name in enumerate(SYSTEMS):
            s = d[d.system == name]
            ax.errorbar(x, s["recall@k"], yerr=s["recall@k_std"] if name == "random" else None,
                        marker="o", markersize=6, linewidth=2, color=f"C{i}", label=name, capsize=3)
        ax.set_xticks(x, [f"{m}\n{n}" for m, n in zip(labels["mốc"], labels["ngày"])])
        ax.set_title("A: test = mọi rating sau mốc" if kind == "A"
                     else "B: test = |train|/4 rating sau mốc")
        ax.set_xlabel(f"mốc chia ({unit})")
        ax.grid(alpha=0.3)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Recall@10")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, fontsize=9, frameon=False)
    fig.suptitle(f"E7: Recall@10 khi dời mốc chia train/test (mốc theo {unit})")
    plt.tight_layout(rect=(0, 0.07, 1, 1))
    plt.savefig(f"Figure/{fname}", dpi=150)
    plt.close(fig)

# --- Hình 3, 4: popularity theo nhóm lịch sử, hai kiểu ---
for unit, fname in [("phân vị", "e7_groups_quantile.png"), ("năm", "e7_groups_year.png")]:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharey=True)
    for ax, kind in zip(axes, ["A", "B"]):
        d = grp[(grp["đơn vị"] == unit) & (grp["kiểu"] == kind) & (grp.system == "popularity")]
        marks = list(dict.fromkeys(d["mốc"]))
        x = np.arange(len(marks))
        for i, lab in enumerate(HIST_LABELS):
            s = d[d.group == lab].set_index("mốc").reindex(marks)
            ax.plot(x, s.recall, marker="o", markersize=6, linewidth=2, color=f"C{i}", label=lab)
            for xi, (r, u) in enumerate(zip(s.recall, s.users)):
                if not np.isnan(r):
                    ax.annotate(f"{u:.0f}", (xi, r), textcoords="offset points", xytext=(0, 6),
                                ha="center", fontsize=7, color="0.35")
        ax.set_xticks(x, marks)
        ax.set_title(f"Kiểu {kind} (số nhỏ = số user trong nhóm)")
        ax.set_xlabel(f"mốc chia ({unit})")
        ax.grid(alpha=0.3)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Recall@10 của popularity")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, fontsize=9, frameon=False,
               title="số phim user đã chấm trong train", title_fontsize=9)
    fig.suptitle(f"E7: popularity theo nhóm độ dài lịch sử (mốc theo {unit})")
    plt.tight_layout(rect=(0, 0.12, 1, 1))
    plt.savefig(f"Figure/{fname}", dpi=150)
    plt.close(fig)
