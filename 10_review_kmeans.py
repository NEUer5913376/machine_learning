from pathlib import Path
# 评论K-Means聚类：构建用户主题画像
# - 文本向量化（TF-IDF），自动选择簇数或手动指定k
# - 以关键词规则为各簇命名（性能/影像/续航/屏幕/性价比/服务）
# - 导出机型×主题的评论量堆叠图与SVD降维散点图
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.decomposition import TruncatedSVD
import argparse
import ast
import matplotlib.pyplot as plt
import seaborn as sns

DATA_DIR = Path(r"C:\Users\amnesia\Desktop\大三上\商务数据分析")
OUTPUT_DIR = Path("output")

plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei']
plt.rcParams['axes.unicode_minus'] = False

def read_reviews():
    rows = []
    for p in DATA_DIR.glob('cleaned_*.csv'):
        try:
            df = pd.read_csv(p, encoding='utf-8')
        except Exception:
            try:
                df = pd.read_csv(p, encoding='GB18030')
            except Exception:
                continue
        model = p.stem.replace('cleaned_', '')
        # build text using tokens if present
        if 'tokens' in df.columns:
            def to_text(x):
                s = str(x)
                if s.startswith('['):
                    try:
                        arr = ast.literal_eval(s)
                        return ' '.join(map(str, arr))
                    except Exception:
                        return s
                return s
            text = df['tokens'].apply(to_text)
        else:
            text = df.get('clean_review', pd.Series([], dtype=str)).astype(str)
        sub = pd.DataFrame({
            'model': model,
            'doc': text,
            'date': pd.to_datetime(df.get('date'), errors='coerce'),
            'has_reply': pd.to_numeric(df.get('has_reply'), errors='coerce')
        })
        rows.append(sub)
    if not rows:
        return pd.DataFrame(columns=['model','doc'])
    return pd.concat(rows, ignore_index=True)

def choose_k(X, min_k=4, max_k=10):
    best_k, best_score = min_k, -1
    ks = list(range(min_k, max_k+1))
    for k in ks:
        km = KMeans(n_clusters=k, n_init='auto', random_state=42)
        labels = km.fit_predict(X)
        try:
            score = silhouette_score(X, labels)
        except Exception:
            score = -1
        if score > best_score:
            best_k, best_score = k, score
    return best_k

def label_by_keywords(top_words):
    name = '综合主题'
    text = ' '.join(top_words)
    rules = [
        ('性能/游戏', ['性能','流畅','不卡顿','游戏','帧','处理器','散热']),
        ('拍照/影像', ['拍照','相机','清晰','色彩','夜景','徕卡']),
        ('续航/充电', ['续航','电池','快充','充电','发烫']),
        ('屏幕/显示', ['屏幕','亮度','护眼','刷新率','显示']),
        ('价格/性价比', ['性价比','价格','实惠','优惠','活动']),
        ('物流/服务', ['物流','快递','包装','客服','服务'])
    ]
    for lab, kws in rules:
        if any(k in text for k in kws):
            return lab
    return name

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--k', type=int, default=None)
    parser.add_argument('--min_k', type=int, default=4)
    parser.add_argument('--max_k', type=int, default=10)
    args = parser.parse_args()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    df = read_reviews()
    df = df.dropna(subset=['doc'])
    vec = TfidfVectorizer(token_pattern=r"[^\s]+", min_df=5, max_df=0.8)
    X = vec.fit_transform(df['doc'])
    k = args.k if args.k else choose_k(X, args.min_k, args.max_k)
    km = KMeans(n_clusters=k, n_init='auto', random_state=42)
    labels = km.fit_predict(X)
    df['cluster'] = labels
    vocab = np.array(vec.get_feature_names_out())
    centers = km.cluster_centers_
    top_terms = []
    for i in range(k):
        idx = centers[i].argsort()[::-1][:20]
        words = vocab[idx].tolist()
        top_terms.append({'cluster': i, 'top_words': ' '.join(words), 'name': label_by_keywords(words)})
    terms_df = pd.DataFrame(top_terms)
    df = df.merge(terms_df[['cluster','name']], on='cluster', how='left')
    df[['model','cluster','name','doc']].to_csv(OUTPUT_DIR / 'review_kmeans_assign.csv', encoding='utf-8-sig', index=False)
    terms_df.to_csv(OUTPUT_DIR / 'review_kmeans_top_words.csv', encoding='utf-8-sig', index=False)
    dist = df.groupby(['model','name']).size().unstack(fill_value=0)
    dist.to_csv(OUTPUT_DIR / 'review_kmeans_model_dist.csv', encoding='utf-8-sig')
    plt.figure(figsize=(12,7))
    dist.plot(kind='bar', stacked=True)
    plt.title('机型评论主题聚类构成（K-Means）')
    plt.xlabel('机型')
    plt.ylabel('评论数量')
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / 'review_kmeans_stacked.png', dpi=200)
    svd = TruncatedSVD(n_components=2, random_state=42)
    coords = svd.fit_transform(X)
    plt.figure(figsize=(10,7))
    sns.scatterplot(x=coords[:,0], y=coords[:,1], hue=df['name'], alpha=0.6, s=10)
    plt.title('评论K-Means聚类（SVD降维）')
    plt.xlabel('成分1')
    plt.ylabel('成分2')
    plt.legend(bbox_to_anchor=(1.02,1), loc='upper left')
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / 'review_kmeans_svd.png', dpi=200)

if __name__ == '__main__':
    main()

