from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
import textwrap

OUTPUT_DIR = Path("output")

plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei']
plt.rcParams['axes.unicode_minus'] = False

def build_summary():
    terms = pd.read_csv(OUTPUT_DIR / 'review_kmeans_top_words.csv')
    dist = pd.read_csv(OUTPUT_DIR / 'review_kmeans_model_dist.csv')
    names = terms['name'].unique().tolist()
    lines = []
    for n in names:
        tw = terms.loc[terms['name'] == n, 'top_words']
        kws = tw.iloc[0].split()[:12] if len(tw) > 0 else []
        if n in dist.columns:
            col = dist[[n]].copy()
            col['model'] = dist.index
            topm = col.sort_values(by=n, ascending=False).head(3)
            ms = [str(topm['model'].iloc[i]) for i in range(len(topm))]
        else:
            ms = []
        line = f"{n}：关键词：{'、'.join(kws)}；代表机型：{'、'.join(ms)}"
        lines.append(line)
    return "\n".join(lines)

def make_report():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    fig = plt.figure(figsize=(11,15))
    gs = fig.add_gridspec(3,2, height_ratios=[1,5,5])
    ax_title = fig.add_subplot(gs[0,:])
    ax_left = fig.add_subplot(gs[1,:])
    ax_right = fig.add_subplot(gs[2,:])
    ax_title.axis('off')
    ax_title.text(0.5, 0.5, '用户评论聚类图文报告', fontsize=24, ha='center', va='center')
    img1 = mpimg.imread(OUTPUT_DIR / 'review_kmeans_stacked.png')
    ax_left.imshow(img1)
    ax_left.axis('off')
    img2 = mpimg.imread(OUTPUT_DIR / 'review_kmeans_svd.png')
    ax_right.imshow(img2)
    ax_right.axis('off')
    fig.text(0.05, 0.94, '摘要', fontsize=16)
    summary = build_summary()
    wrapped = textwrap.fill(summary, width=80)
    fig.text(0.05, 0.91, wrapped, fontsize=12, va='top')
    plt.tight_layout()
    fig.savefig(OUTPUT_DIR / 'review_kmeans_report.png', dpi=200)

if __name__ == '__main__':
    make_report()

