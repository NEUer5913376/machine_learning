from pathlib import Path
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt
import seaborn as sns

DATA_DIR = Path(r"C:\Users\amnesia\Desktop\大三上\商务数据分析")
OUTPUT_DIR = Path("output")

plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei']
plt.rcParams['axes.unicode_minus'] = False

def norm_model(s):
    s = str(s)
    for rep in ['REDMI', 'Redmi', 'XIAOMI', 'Xiaomi', '小米', ' ', '_']:
        s = s.replace(rep, '')
    return s.lower()

def read_prices():
    df = pd.read_csv(OUTPUT_DIR / 'excel_prices_raw.csv')
    df['norm'] = df['model'].apply(norm_model)
    return df[['model','norm','price']]

def read_specs():
    df = pd.read_csv(OUTPUT_DIR / 'comparison_specs_dataset.csv')
    df['norm'] = df['norm']
    feats = ['main_mp','ram_gb','rom_gb','battery_mah','refresh_hz','screen_inch']
    return df[['norm','model','band'] + [c for c in feats if c in df.columns]]

def read_sales_and_rating():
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
        norm = norm_model(model)
        n = len(df)
        sent = pd.to_numeric(df.get('sentiment'), errors='coerce')
        lab = pd.to_numeric(df.get('label'), errors='coerce')
        good_rate = np.nan
        if sent is not None and sent.notna().any():
            good_rate = (sent > 0.5).mean()
        if np.isnan(good_rate) and lab is not None and lab.notna().any():
            good_rate = (lab == 1).mean()
        rows.append({'norm': norm, 'sales': n, 'good_rate': good_rate})
    return pd.DataFrame(rows)

def build_dataset():
    prices = read_prices()
    specs = read_specs()
    sr = read_sales_and_rating()
    df = specs.merge(prices[['norm','price']], on='norm', how='left').merge(sr, on='norm', how='left')
    return df

def select_k_and_cluster(Xs):
    best_k, best_score, best_km = None, -1, None
    for k in [3,4,5]:
        km = KMeans(n_clusters=k, n_init='auto', random_state=42)
        labels = km.fit_predict(Xs)
        try:
            score = silhouette_score(Xs, labels)
        except Exception:
            score = -1
        if score > best_score:
            best_k, best_score, best_km = k, score, km
    return best_km

def name_clusters(centers_df):
    labels = {}
    for i, row in centers_df.iterrows():
        high_price = row.get('price', np.nan) >= centers_df['price'].median() if 'price' in centers_df.columns else False
        perf = np.nanmean([row.get('ram_gb', np.nan), row.get('rom_gb', np.nan), row.get('refresh_hz', np.nan)])
        perf_high = perf >= centers_df[['ram_gb','rom_gb','refresh_hz']].median().mean()
        camera_high = row.get('main_mp', np.nan) >= centers_df['main_mp'].median() if 'main_mp' in centers_df.columns else False
        value_high = (row.get('good_rate', 0) >= centers_df['good_rate'].median()) and (row.get('price', 1e9) <= centers_df['price'].median())
        if high_price and camera_high and perf_high:
            labels[i] = '影像旗舰'
        elif perf_high and not high_price:
            labels[i] = '性能党机型'
        elif value_high:
            labels[i] = '性价比机型'
        else:
            labels[i] = '均衡机型'
    return labels

def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    df = build_dataset()
    feats = ['price','main_mp','ram_gb','rom_gb','refresh_hz','battery_mah','sales','good_rate']
    feats = [f for f in feats if f in df.columns]
    X = df[feats].copy()
    for c in feats:
        X[c] = pd.to_numeric(X[c], errors='coerce')
    X = X.fillna(X.median(numeric_only=True))
    scaler = StandardScaler()
    Xs = scaler.fit_transform(X)
    km = select_k_and_cluster(Xs)
    df['cluster'] = km.predict(Xs)
    centers = pd.DataFrame(km.cluster_centers_, columns=feats)
    centers = pd.DataFrame(scaler.inverse_transform(centers), columns=feats)
    centers['cluster'] = range(len(centers))
    names = name_clusters(centers)
    centers['cluster_name'] = centers['cluster'].map(names)
    df['cluster_name'] = df['cluster'].map(names)
    df[['model','band','cluster','cluster_name'] + feats].to_csv(OUTPUT_DIR / 'kmeans_segments_assign.csv', encoding='utf-8-sig', index=False)
    centers.to_csv(OUTPUT_DIR / 'kmeans_segments_centers.csv', encoding='utf-8-sig', index=False)
    pca = PCA(n_components=2, random_state=42)
    coords = pca.fit_transform(Xs)
    plt.figure(figsize=(10,7))
    sns.scatterplot(x=coords[:,0], y=coords[:,1], hue=df['cluster_name'], style=df['band'], palette='tab10')
    plt.title('产品聚类（K-Means，PCA降维）')
    plt.xlabel('主成分1')
    plt.ylabel('主成分2')
    plt.legend(bbox_to_anchor=(1.02,1), loc='upper left')
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / 'kmeans_segments_pca.png', dpi=200)

    comp = df.groupby(['cluster_name','band']).size().unstack(fill_value=0)
    plt.figure(figsize=(10,6))
    comp.plot(kind='bar', stacked=True)
    plt.title('聚类与价位段构成')
    plt.xlabel('聚类画像')
    plt.ylabel('机型数量')
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / 'kmeans_segments_band_stacked.png', dpi=200)

if __name__ == '__main__':
    main()

