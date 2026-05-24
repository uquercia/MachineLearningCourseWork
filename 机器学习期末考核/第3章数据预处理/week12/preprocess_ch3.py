# -*- coding: utf-8 -*-
"""
第3章数据集 - 数据获取与预处理
中文学术论文文本分类数据集
任务：数据导入、清洗、缺失值处理、异常值处理、特征工程与特征选择
"""

import os
import pandas as pd
import numpy as np
import re
from collections import Counter

# ===================== 路径配置 =====================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(os.path.dirname(BASE_DIR), "第3章 数据集", "data")
STOP_FILE = os.path.join(os.path.dirname(BASE_DIR), "第3章 数据集", "stop.txt")
KEYWORD_FILE = os.path.join(os.path.dirname(BASE_DIR), "第3章 数据集", "keyword_list.txt")
OUTPUT_DIR = BASE_DIR

# 列名定义（数据无表头，共12列）
COL_NAMES = [
    "file_path",       # 0: 文件路径
    "category",        # 1: 分类号（标签）
    "title",           # 2: 论文标题
    "author_keywords", # 3: 作者关键词
    "abstract",        # 4: 摘要
    "keywords_seg",    # 5: 关键词分词
    "keywords_pos",    # 6: 关键词词性
    "abstract_seg",    # 7: 摘要分词
    "abstract_pos",    # 8: 摘要词性
    "tfidf_words",     # 9: TF-IDF关键词
    "textrank_words",  # 10: TextRank关键词
    "other_words",     # 11: 其他关键词
]

def load_stopwords(filepath):
    """加载停用词表"""
    if not os.path.exists(filepath):
        print(f"[警告] 停用词文件不存在: {filepath}")
        return set()
    with open(filepath, "r", encoding="utf-8") as f:
        stopwords = set(line.strip() for line in f if line.strip())
    print(f"[停用词] 加载 {len(stopwords)} 个停用词")
    return stopwords

def load_keyword_list(filepath):
    """加载关键词频率表"""
    if not os.path.exists(filepath):
        print(f"[警告] 关键词文件不存在: {filepath}")
        return {}
    keyword_freq = {}
    with open(filepath, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) == 2:
                keyword_freq[parts[0]] = int(parts[1])
    print(f"[关键词表] 加载 {len(keyword_freq)} 个关键词")
    return keyword_freq


# ============================================================
# 1. 获取/导入原始数据集
# ============================================================
print("=" * 70)
print("步骤1：获取/导入原始数据集")
print("=" * 70)

train_df = pd.read_csv(os.path.join(DATA_DIR, "train.csv"), header=None, names=COL_NAMES, encoding="utf-8")
val_df = pd.read_csv(os.path.join(DATA_DIR, "val.csv"), header=None, names=COL_NAMES, encoding="utf-8")
test_df = pd.read_csv(os.path.join(DATA_DIR, "test.csv"), header=None, names=COL_NAMES, encoding="utf-8")

print(f"训练集: {train_df.shape[0]} 条, {train_df.shape[1]} 列")
print(f"验证集: {val_df.shape[0]} 条, {val_df.shape[1]} 列")
print(f"测试集: {test_df.shape[0]} 条, {test_df.shape[1]} 列")
print(f"总计: {train_df.shape[0] + val_df.shape[0] + test_df.shape[0]} 条")
print()

# 显示各列缺失情况
print("训练集各列缺失值数量:")
for col in COL_NAMES:
    miss = train_df[col].isnull().sum()
    print(f"  {col:20s}: {miss:5d} ({miss/len(train_df)*100:.1f}%)")
print()


# ============================================================
# 2. 数据清洗（去重、格式统一）
# ============================================================
print("=" * 70)
print("步骤2：数据清洗（去重、格式统一）")
print("=" * 70)

def clean_dataframe(df, name="数据集"):
    """清洗单个数据集"""
    n_before = len(df)

    # 2.1 去除完全重复行
    df = df.drop_duplicates().reset_index(drop=True)
    n_after_dedup = len(df)
    print(f"  [{name}] 去重: {n_before} -> {n_after_dedup} (删除 {n_before - n_after_dedup} 条)")

    # 2.2 去除标题+标签都相同的近似重复
    dup_mask = df.duplicated(subset=["title", "category"], keep="first")
    n_title_dup = dup_mask.sum()
    df = df[~dup_mask].reset_index(drop=True)
    print(f"  [{name}] 标题+标签去重: 删除 {n_title_dup} 条")

    # 2.3 格式统一：去除前后空格
    for col in ["title", "abstract", "author_keywords", "keywords_seg", "abstract_seg"]:
        df[col] = df[col].astype(str).str.strip()
        # 将 "nan" 字符串还原为 NaN
        df[col] = df[col].replace("nan", np.nan)

    # 2.4 标签格式统一：统一大写
    df["category"] = df["category"].str.upper().str.strip()

    print(f"  [{name}] 清洗后: {len(df)} 条")
    return df

train_df = clean_dataframe(train_df, "训练集")
val_df = clean_dataframe(val_df, "验证集")
test_df = clean_dataframe(test_df, "测试集")
print()


# ============================================================
# 3. 处理缺失值
# ============================================================
print("=" * 70)
print("步骤3：处理缺失值（填充/删除）")
print("=" * 70)

def handle_missing(df, name="数据集"):
    """处理缺失值"""
    print(f"\n  [{name}] 缺失值处理前:")
    for col in COL_NAMES:
        miss = df[col].isnull().sum()
        if miss > 0:
            print(f"    {col:20s}: {miss:5d} 缺失")

    # 策略说明:
    # - file_path: 非建模关键列，缺失保留NaN
    # - category(标签): 必须存在，缺失则删除整行
    # - title: 必须存在，缺失则删除整行
    # - author_keywords: 用空字符串填充
    # - abstract: 用空字符串填充（部分论文可能无摘要）
    # - 分词/词性列: 依赖原文本，缺失用空字符串填充
    # - tfidf/textrank/other: 辅助列，缺失率高，用空字符串填充

    # 删除标签或标题缺失的行
    n_before = len(df)
    df = df.dropna(subset=["category", "title"]).reset_index(drop=True)
    n_after = len(df)
    print(f"  [{name}] 删除标签/标题缺失行: {n_before - n_after} 条")

    # 其余文本列用空字符串填充
    text_cols = ["author_keywords", "abstract", "keywords_seg", "abstract_seg",
                 "keywords_pos", "abstract_pos", "tfidf_words", "textrank_words", "other_words"]
    for col in text_cols:
        df[col] = df[col].fillna("")

    # file_path 用空字符串填充
    df["file_path"] = df["file_path"].fillna("")

    print(f"  [{name}] 处理后总缺失: {df.isnull().sum().sum()}")
    return df

train_df = handle_missing(train_df, "训练集")
val_df = handle_missing(val_df, "验证集")
test_df = handle_missing(test_df, "测试集")
print()


# ============================================================
# 4. 检测并处理异常值
# ============================================================
print("=" * 70)
print("步骤4：检测并处理异常值")
print("=" * 70)

def detect_anomalies(df, name="数据集"):
    """检测文本类数据的异常值"""
    anomaly_count = 0

    # 4.1 标签格式异常：不符合 "F+数字" 模式
    pattern = re.compile(r"^F\d{2,4}$")
    invalid_label = df["category"].apply(lambda x: not bool(pattern.match(str(x))))
    n_invalid = invalid_label.sum()
    if n_invalid > 0:
        print(f"  [{name}] 标签格式异常（非F+数字）: {n_invalid} 条")
        print(f"    示例: {df.loc[invalid_label, 'category'].head(5).tolist()}")
        # 删除标签格式异常的行
        df = df[~invalid_label].reset_index(drop=True)
        anomaly_count += n_invalid
    else:
        print(f"  [{name}] 标签格式检查通过")

    # 4.2 标题长度异常：过短（<2字）或过长（>200字）
    df["_title_len"] = df["title"].str.len()
    short_mask = df["_title_len"] < 2
    long_mask = df["_title_len"] > 200
    n_short = short_mask.sum()
    n_long = long_mask.sum()
    print(f"  [{name}] 标题过短(<2字): {n_short} 条, 过长(>200字): {n_long} 条")
    if n_short > 0:
        df = df[~short_mask].reset_index(drop=True)
        anomaly_count += n_short

    # 4.3 摘要长度异常检测
    df["_abs_len"] = df["abstract"].str.len()
    print(f"  [{name}] 摘要长度统计: 均值={df['_abs_len'].mean():.0f}, "
          f"中位数={df['_abs_len'].median():.0f}, "
          f"最大={df['_abs_len'].max()}, 空摘要={( df['_abs_len']==0).sum()} 条")

    # 4.4 类别分布检测：低频类别预警
    label_counts = df["category"].value_counts()
    rare_labels = label_counts[label_counts < 5]
    if len(rare_labels) > 0:
        print(f"  [{name}] 低频类别（<5条）: {len(rare_labels)} 个类别")
        print(f"    {dict(rare_labels.head(10))}")
    else:
        print(f"  [{name}] 无极低频类别")

    # 清理临时列
    df = df.drop(columns=["_title_len", "_abs_len"], errors="ignore")

    print(f"  [{name}] 异常值处理删除 {anomaly_count} 条, 剩余 {len(df)} 条")
    return df

train_df = detect_anomalies(train_df, "训练集")
val_df = detect_anomalies(val_df, "验证集")
test_df = detect_anomalies(test_df, "测试集")
print()


# ============================================================
# 5. 特征工程与特征选择
# ============================================================
print("=" * 70)
print("步骤5：特征工程与特征选择")
print("=" * 70)

stopwords = load_stopwords(STOP_FILE)
keyword_freq = load_keyword_list(KEYWORD_FILE)

def feature_engineering(df, stopwords, name="数据集"):
    """构建文本特征"""
    print(f"\n  [{name}] 特征工程:")

    # 5.1 标题长度
    df["title_len"] = df["title"].str.len()
    print(f"    title_len: 均值={df['title_len'].mean():.1f}")

    # 5.2 摘要长度
    df["abstract_len"] = df["abstract"].str.len()
    print(f"    abstract_len: 均值={df['abstract_len'].mean():.1f}")

    # 5.3 关键词数量
    df["num_keywords"] = df["author_keywords"].apply(
        lambda x: len([k for k in str(x).split() if k.strip()]) if pd.notna(x) and x != "" else 0
    )
    print(f"    num_keywords: 均值={df['num_keywords'].mean():.1f}")

    # 5.4 摘要分词数量（去停用词后）
    def count_words_no_stop(seg_text):
        if not seg_text or seg_text == "":
            return 0
        words = [w for w in str(seg_text).split() if w not in stopwords and len(w) > 1]
        return len(words)

    df["abstract_word_count"] = df["abstract_seg"].apply(count_words_no_stop)
    print(f"    abstract_word_count(去停用词): 均值={df['abstract_word_count'].mean():.1f}")

    # 5.5 标题分词数量
    df["title_word_count"] = df["keywords_seg"].apply(
        lambda x: len(str(x).split()) if x and x != "" else 0
    )
    print(f"    title_word_count: 均值={df['title_word_count'].mean():.1f}")

    # 5.6 是否有摘要
    df["has_abstract"] = (df["abstract_len"] > 0).astype(int)
    print(f"    has_abstract: 有摘要比例={df['has_abstract'].mean():.2%}")

    # 5.7 是否有作者关键词
    df["has_keywords"] = (df["num_keywords"] > 0).astype(int)
    print(f"    has_keywords: 有关键词比例={df['has_keywords'].mean():.2%}")

    # 5.8 标签编码（数值化）
    # 提取分类号中的数字部分作为大类
    df["category_major"] = df["category"].str.extract(r"F(\d)")[0].astype(str)
    major_counts = df["category_major"].value_counts().sort_index()
    print(f"    大类分布: {dict(major_counts)}")

    return df

train_df = feature_engineering(train_df, stopwords, "训练集")
val_df = feature_engineering(val_df, stopwords, "验证集")
test_df = feature_engineering(test_df, stopwords, "测试集")

# 特征选择：选取最终建模可用的特征列
feature_cols = ["title_len", "abstract_len", "num_keywords", "abstract_word_count",
                "title_word_count", "has_abstract", "has_keywords"]
print(f"\n最终选取的数值特征 ({len(feature_cols)} 个): {feature_cols}")
print(f"文本特征（后续可用TF-IDF/Word2Vec构建）: title, abstract, keywords_seg, abstract_seg")
print(f"标签列: category（共 {train_df['category'].nunique()} 个类别）")

# 数值特征概览
print("\n训练集数值特征统计:")
print(train_df[feature_cols].describe().to_string())
print()


# ============================================================
# 汇总输出
# ============================================================
print("=" * 70)
print("数据预处理完成 - 汇总")
print("=" * 70)
print(f"训练集: {len(train_df)} 条")
print(f"验证集: {len(val_df)} 条")
print(f"测试集: {len(test_df)} 条")
print(f"类别数: {train_df['category'].nunique()}")
print(f"数值特征: {len(feature_cols)} 个")
print(f"文本特征: 4 个（title, abstract, keywords_seg, abstract_seg）")

# 保存预处理后数据
save_dir = os.path.join(OUTPUT_DIR, "processed_data")
os.makedirs(save_dir, exist_ok=True)
train_df.to_csv(os.path.join(save_dir, "train_cleaned.csv"), index=False, encoding="utf-8-sig")
val_df.to_csv(os.path.join(save_dir, "val_cleaned.csv"), index=False, encoding="utf-8-sig")
test_df.to_csv(os.path.join(save_dir, "test_cleaned.csv"), index=False, encoding="utf-8-sig")
print(f"\n预处理后数据已保存至: {save_dir}")
print("  - train_cleaned.csv")
print("  - val_cleaned.csv")
print("  - test_cleaned.csv")
print("\n全部任务完成。")
