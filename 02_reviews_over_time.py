import os
# 描述性统计：评论数量时间趋势
# - 计算每日评论数与7日滚动均线，对比活动/新品节点的波动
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
    df['date'] = pd.to_datetime(df['date'], errors='coerce', infer_datetime_format=True)
    return df

def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    df = load_reviews(DATA_DIR)
    if df.empty or 'date' not in df.columns:
        raise SystemExit('数据缺失：无法找到日期字段')
    df = df.dropna(subset=['date'])
    daily = df.groupby(df['date'].dt.date).size().rename('count').to_frame()
    daily.index = pd.to_datetime(daily.index)
    daily['rolling7'] = daily['count'].rolling(7, min_periods=1).mean()
    plt.figure(figsize=(12, 6))
    plt.plot(daily.index, daily['count'], label='每日评论数', color='#4C78A8')
    plt.plot(daily.index, daily['rolling7'], label='7日均线', color='#F58518')
    plt.title('评论数量时间趋势')
    plt.xlabel('日期')
    plt.ylabel('评论数量')
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / 'reviews_over_time.png', dpi=200)
    daily.to_csv(OUTPUT_DIR / 'reviews_over_time_daily.csv', encoding='utf-8-sig')

if __name__ == '__main__':
    main()
