import os
# 描述性统计：情感分值分布
# - 读取所有cleaned_*.csv的情感分值，绘制直方图与KDE
# - 导出均值/中位数/分位数统计用于报告
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

DATA_DIR = Path(r"C:\Users\amnesia\Desktop\大三上\商务数据分析")
OUTPUT_DIR = Path("output")

plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei']
plt.rcParams['axes.unicode_minus'] = False

def read_csv_with_fallback(p):
    for enc in ['utf-8', 'utf-8-sig', 'GB18030']:
        try:
            return pd.read_csv(p, encoding=enc)
        except Exception:
            continue
    return pd.read_csv(p, encoding=None)

def load_reviews(dir_path):
    dfs = []
    for p in dir_path.glob('cleaned_*.csv'):
        df = read_csv_with_fallback(p)
        df['model'] = p.stem.replace('cleaned_', '')
        dfs.append(df)
    if not dfs:
        return pd.DataFrame()
    df = pd.concat(dfs, ignore_index=True)
    if 'sentiment' in df.columns:
        df['sentiment'] = pd.to_numeric(df['sentiment'], errors='coerce')
    if 'date' in df.columns:
        df['date'] = pd.to_datetime(df['date'], errors='coerce', infer_datetime_format=True)
    return df

def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    df = load_reviews(DATA_DIR)
    if df.empty or 'sentiment' not in df.columns:
        raise SystemExit('数据缺失：无法找到情感分值字段')
    s = df['sentiment'].dropna()
    stats = s.describe(percentiles=[0.25, 0.5, 0.75])
    plt.figure(figsize=(10, 6))
    sns.histplot(s, bins=30, kde=True, color='#4C78A8')
    plt.title('情感分值分布')
    plt.xlabel('情感分值')
    plt.ylabel('评论数量')
    mean_v = s.mean()
    med_v = s.median()
    plt.axvline(mean_v, color='red', linestyle='--', label=f'均值: {mean_v:.3f}')
    plt.axvline(med_v, color='green', linestyle='--', label=f'中位数: {med_v:.3f}')
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / 'sentiment_distribution.png', dpi=200)
    stats.to_csv(OUTPUT_DIR / 'sentiment_distribution_stats.csv', encoding='utf-8-sig')

if __name__ == '__main__':
    main()

