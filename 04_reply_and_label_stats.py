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
    if 'has_reply' in df.columns:
        df['has_reply'] = pd.to_numeric(df['has_reply'], errors='coerce').fillna(0).astype(int)
    if 'label' in df.columns:
        df['label'] = pd.to_numeric(df['label'], errors='coerce')
    return df

def plot_reply_rate_by_model(df):
    if 'has_reply' not in df.columns:
        return
    grp = df.groupby('model')['has_reply'].mean().sort_values(ascending=False)
    top = grp.head(10)
    plt.figure(figsize=(10, 6))
    sns.barplot(x=top.index, y=top.values, color='#4C78A8')
    plt.title('各机型商家回复率Top10')
    plt.xlabel('机型')
    plt.ylabel('回复率')
    for i, v in enumerate(top.values):
        plt.text(i, v, f"{v:.2%}", ha='center', va='bottom', fontsize=9)
    plt.xticks(rotation=30)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / 'reply_rate_by_model.png', dpi=200)
    grp.to_csv(OUTPUT_DIR / 'reply_rate_by_model.csv', encoding='utf-8-sig')

def plot_label_distribution(df):
    if 'label' not in df.columns:
        return
    cnt = df['label'].dropna().value_counts().sort_index()
    plt.figure(figsize=(8, 6))
    sns.barplot(x=cnt.index.astype(str), y=cnt.values, color='#F58518')
    plt.title('评论标签分布')
    plt.xlabel('标签')
    plt.ylabel('评论数量')
    for i, v in enumerate(cnt.values):
        plt.text(i, v, str(v), ha='center', va='bottom', fontsize=9)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / 'label_distribution.png', dpi=200)
    cnt.to_csv(OUTPUT_DIR / 'label_distribution.csv', encoding='utf-8-sig')

def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    df = load_reviews(DATA_DIR)
    if df.empty:
        raise SystemExit('数据缺失：无法加载评论数据')
    plot_reply_rate_by_model(df)
    plot_label_distribution(df)

if __name__ == '__main__':
    main()

