from pathlib import Path
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt
import seaborn as sns

DATA_DIR = Path(r"C:\Users\amnesia\Desktop\大三上\商务数据分析")
OUTPUT_DIR = Path("output")

plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei']
plt.rcParams['axes.unicode_minus'] = False

def load_specs():
    p = OUTPUT_DIR / 'comparison_specs_dataset.csv'
    df = pd.read_csv(p)
    feats = ['ram_gb','rom_gb','battery_mah','refresh_hz','main_mp','screen_inch']
    feats = [f for f in feats if f in df.columns]
    df = df.dropna(subset=['price'])
    X = df[feats].fillna(df[feats].median())
    scaler = StandardScaler()
    Xs = scaler.fit_transform(X)
    km = KMeans(n_clusters=4, n_init='auto', random_state=42)
    df['cluster'] = km.fit_predict(Xs)
    centers = pd.DataFrame(km.cluster_centers_, columns=feats)
    centers = pd.DataFrame(scaler.inverse_transform(centers), columns=feats)
    centers['cluster'] = range(len(centers))
    df[['model','price','band','cluster']].to_csv(OUTPUT_DIR / 'spec_kmeans_assign.csv', encoding='utf-8-sig', index=False)
    centers.to_csv(OUTPUT_DIR / 'spec_kmeans_centers.csv', encoding='utf-8-sig', index=False)
    pca = PCA(n_components=2, random_state=42)
    coords = pca.fit_transform(Xs)
    plt.figure(figsize=(10,7))
    sns.scatterplot(x=coords[:,0], y=coords[:,1], hue=df['cluster'], style=df['band'], palette='tab10')
    plt.title('机型规格聚类（PCA降维）')
    plt.xlabel('主成分1')
    plt.ylabel('主成分2')
    plt.legend(bbox_to_anchor=(1.02,1), loc='upper left')
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / 'spec_kmeans_pca.png', dpi=200)

if __name__ == '__main__':
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    load_specs()

