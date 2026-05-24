# -*- coding: utf-8 -*-
"""
第3章数据集 - 探索性数据分析（EDA）
绘制数据分布图、相关性热力图等
"""

import os
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm

# 设置中文字体
plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROCESSED_DIR = os.path.join(BASE_DIR, "processed_data")
FIG_DIR = os.path.join(BASE_DIR, "figures")
os.makedirs(FIG_DIR, exist_ok=True)

# 加载清洗后数据
print("加载数据...")
train_df = pd.read_csv(os.path.join(PROCESSED_DIR, "train_cleaned.csv"), encoding="utf-8-sig")
print(f"训练集: {train_df.shape}")

feature_cols = ["title_len", "abstract_len", "num_keywords",
                "abstract_word_count", "title_word_count"]

# ============================================================
# 图1: 类别分布（Top 20）
# ============================================================
print("绘制图1: 类别分布...")
fig, ax = plt.subplots(figsize=(12, 6))
top20 = train_df["category"].value_counts().head(20)
bars = ax.bar(range(len(top20)), top20.values, color=plt.cm.Set3(np.linspace(0, 1, 20)))
ax.set_xticks(range(len(top20)))
ax.set_xticklabels(top20.index, rotation=45, ha="right", fontsize=9)
ax.set_xlabel("分类号")
ax.set_ylabel("样本数量")
ax.set_title("训练集类别分布（Top 20）")
for i, v in enumerate(top20.values):
    ax.text(i, v + 10, str(v), ha="center", fontsize=8)
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "01_类别分布_top20.png"), dpi=150)
plt.close()
print("  -> 01_类别分布_top20.png")

# ============================================================
# 图2: 大类分布饼图
# ============================================================
print("绘制图2: 大类分布饼图...")
fig, ax = plt.subplots(figsize=(8, 8))
major_counts = train_df["category_major"].value_counts().sort_index()
colors = plt.cm.Paired(np.linspace(0, 1, len(major_counts)))
wedges, texts, autotexts = ax.pie(major_counts.values,
                                   labels=[f"F{k}xx" for k in major_counts.index],
                                   autopct="%1.1f%%", colors=colors, startangle=90)
ax.set_title("训练集大类分布")
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "02_大类分布饼图.png"), dpi=150)
plt.close()
print("  -> 02_大类分布饼图.png")

# ============================================================
# 图3: 数值特征分布直方图
# ============================================================
print("绘制图3: 数值特征分布...")
fig, axes = plt.subplots(2, 3, figsize=(15, 9))
axes = axes.flatten()
for i, col in enumerate(feature_cols):
    ax = axes[i]
    data = train_df[col].dropna()
    ax.hist(data, bins=40, color="steelblue", edgecolor="white", alpha=0.8)
    ax.set_title(col, fontsize=11)
    ax.set_xlabel("值")
    ax.set_ylabel("频数")
    # 标注均值和中位数
    mean_val = data.mean()
    median_val = data.median()
    ax.axvline(mean_val, color="red", linestyle="--", linewidth=1.2, label=f"均值={mean_val:.1f}")
    ax.axvline(median_val, color="green", linestyle="-.", linewidth=1.2, label=f"中位数={median_val:.1f}")
    ax.legend(fontsize=8)

# 第6个子图: has_abstract 柱状图
ax = axes[5]
has_abs = train_df["has_abstract"].value_counts().sort_index()
ax.bar(["无摘要(0)", "有摘要(1)"], has_abs.values, color=["salmon", "mediumseagreen"])
ax.set_title("has_abstract 分布")
ax.set_ylabel("频数")
for j, v in enumerate(has_abs.values):
    ax.text(j, v + 30, str(v), ha="center")

plt.suptitle("数值特征分布", fontsize=14, y=1.01)
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "03_数值特征分布.png"), dpi=150, bbox_inches="tight")
plt.close()
print("  -> 03_数值特征分布.png")

# ============================================================
# 图4: 数值特征箱线图
# ============================================================
print("绘制图4: 数值特征箱线图...")
fig, axes = plt.subplots(1, 5, figsize=(16, 5))
for i, col in enumerate(feature_cols):
    ax = axes[i]
    bp = ax.boxplot(train_df[col].dropna(), patch_artist=True,
                    boxprops=dict(facecolor="lightskyblue"))
    ax.set_title(col, fontsize=10)
    ax.set_ylabel("值")
plt.suptitle("数值特征箱线图", fontsize=13)
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "04_数值特征箱线图.png"), dpi=150)
plt.close()
print("  -> 04_数值特征箱线图.png")

# ============================================================
# 图5: 数值特征相关性热力图
# ============================================================
print("绘制图5: 相关性热力图...")
all_num_cols = feature_cols + ["has_abstract", "has_keywords"]
corr_matrix = train_df[all_num_cols].corr()
fig, ax = plt.subplots(figsize=(9, 7))
im = ax.imshow(corr_matrix.values, cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")
ax.set_xticks(range(len(all_num_cols)))
ax.set_yticks(range(len(all_num_cols)))
ax.set_xticklabels(all_num_cols, rotation=45, ha="right", fontsize=9)
ax.set_yticklabels(all_num_cols, fontsize=9)
# 标注数值
for i in range(len(all_num_cols)):
    for j in range(len(all_num_cols)):
        val = corr_matrix.values[i, j]
        color = "white" if abs(val) > 0.6 else "black"
        ax.text(j, i, f"{val:.2f}", ha="center", va="center", fontsize=8, color=color)
plt.colorbar(im, ax=ax, shrink=0.8)
ax.set_title("数值特征相关性热力图")
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "05_相关性热力图.png"), dpi=150)
plt.close()
print("  -> 05_相关性热力图.png")

# ============================================================
# 图6: 各大类的摘要长度分布
# ============================================================
print("绘制图6: 各大类摘要长度分布...")
fig, ax = plt.subplots(figsize=(10, 6))
major_cats = sorted(train_df["category_major"].unique())
data_by_major = [train_df[train_df["category_major"] == m]["abstract_len"].dropna().values
                 for m in major_cats]
bp = ax.boxplot(data_by_major, labels=[f"F{m}xx" for m in major_cats],
                patch_artist=True)
colors_box = plt.cm.Set2(np.linspace(0, 1, len(major_cats)))
for patch, color in zip(bp["boxes"], colors_box):
    patch.set_facecolor(color)
ax.set_xlabel("大类")
ax.set_ylabel("摘要长度")
ax.set_title("各大类摘要长度分布箱线图")
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "06_大类摘要长度分布.png"), dpi=150)
plt.close()
print("  -> 06_大类摘要长度分布.png")

# ============================================================
# 图7: 标题长度 vs 摘要长度 散点图
# ============================================================
print("绘制图7: 标题长度 vs 摘要长度...")
fig, ax = plt.subplots(figsize=(8, 6))
subset = train_df[train_df["abstract_len"] > 0].sample(n=min(3000, len(train_df)), random_state=42)
scatter = ax.scatter(subset["title_len"], subset["abstract_len"],
                     c=subset["category_major"].astype(int),
                     cmap="tab10", alpha=0.4, s=15, edgecolors="none")
ax.set_xlabel("标题长度（字符数）")
ax.set_ylabel("摘要长度（字符数）")
ax.set_title("标题长度 vs 摘要长度（按大类着色）")
plt.colorbar(scatter, ax=ax, label="大类编号")
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "07_标题vs摘要长度散点.png"), dpi=150)
plt.close()
print("  -> 07_标题vs摘要长度散点.png")

# ============================================================
# 图8: 关键词数量与类别的关系
# ============================================================
print("绘制图8: 关键词数量分布...")
fig, ax = plt.subplots(figsize=(8, 5))
kw_counts = train_df["num_keywords"].value_counts().sort_index()
ax.bar(kw_counts.index, kw_counts.values, color="coral", edgecolor="white")
ax.set_xlabel("关键词数量")
ax.set_ylabel("样本数")
ax.set_title("作者关键词数量分布")
for x, y in zip(kw_counts.index, kw_counts.values):
    if y > 50:
        ax.text(x, y + 20, str(y), ha="center", fontsize=8)
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "08_关键词数量分布.png"), dpi=150)
plt.close()
print("  -> 08_关键词数量分布.png")

print(f"\n所有图表已保存至: {FIG_DIR}")
print("EDA完成。")
