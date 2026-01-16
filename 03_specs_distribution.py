from pathlib import Path
# 描述性统计：内存/存储容量分布
# - 汇总各机型评论中的RAM/ROM取值，按容量计数并导出柱状图与CSV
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
    df['ram'] = pd.to_numeric(df.get('ram'), errors='coerce')
    df['rom'] = pd.to_numeric(df.get('rom'), errors='coerce')
    return df

def barplot_counts(series, title, xlabel, outfile):
    cnt = series.dropna().astype(int).value_counts().sort_index()
    plt.figure(figsize=(8, 6))
    sns.barplot(x=cnt.index.astype(str), y=cnt.values, color='#4C78A8')
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel('评论数量')
    for i, v in enumerate(cnt.values):
        plt.text(i, v, str(v), ha='center', va='bottom', fontsize=9)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / outfile, dpi=200)
    cnt.to_csv(OUTPUT_DIR / (Path(outfile).stem + '.csv'), encoding='utf-8-sig')

def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    df = load_reviews(DATA_DIR)
    if df.empty:
        raise SystemExit('数据缺失：无法加载规格字段')
    barplot_counts(df['ram'], '内存容量分布', '内存(GB)', 'ram_distribution.png')
    barplot_counts(df['rom'], '存储容量分布', '存储(GB)', 'rom_distribution.png')

if __name__ == '__main__':
    main()
