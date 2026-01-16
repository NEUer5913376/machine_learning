from pathlib import Path
# Apriori关联规则挖掘（目标：找出“参数组合→高销量/评价偏低”的相关性）
# 方法要点：
# - 支持度 support(A→B) = P(A∩B)
# - 置信度 confidence(A→B) = P(B|A) = support(A∩B) / support(A)
# - 提升度 lift(A→B) = confidence / support(B)
# 实现说明：
# - 将机型规格、价位段、评论主题信号等转换为事务项并One-Hot编码
# - 生成全部规则后筛选“销量:高销量”为后件，做去重与排序
# - 柱状图按综合评分排序；散点图显示置信度-提升度分布，点大小=支持度，颜色=前件项数
import pandas as pd
import numpy as np
from mlxtend.frequent_patterns import apriori, association_rules
import argparse
import matplotlib.pyplot as plt

DATA_DIR = Path(r"C:\Users\amnesia\Desktop\大三上\商务数据分析")
OUTPUT_DIR = Path("output")

plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei']
plt.rcParams['axes.unicode_minus'] = False

def norm_model(s):
    s = str(s)
    for rep in ['REDMI','Redmi','XIAOMI','Xiaomi','小米',' ','_']:
        s = s.replace(rep,'')
    return s.lower()

def load_base():
    try:
        df = pd.read_csv(OUTPUT_DIR / 'decision_tree_dataset.csv')
        df['norm'] = df['model'].apply(norm_model)
        seg = None
        try:
            seg = pd.read_csv(OUTPUT_DIR / 'kmeans_segments_assign.csv')
            seg['norm'] = seg['model'].apply(norm_model)
            seg = seg[['norm','cluster_name']]
        except Exception:
            seg = pd.DataFrame(columns=['norm','cluster_name'])
        df = df.merge(seg, on='norm', how='left')
        return df
    except Exception:
        seg = pd.read_csv(OUTPUT_DIR / 'kmeans_segments_assign.csv')
        seg['norm'] = seg['model'].apply(norm_model)
        return seg

def to_items(df):
    items = []
    sales_series = df['eval_count'] if 'eval_count' in df.columns else df.get('sales')
    sales_thresh = sales_series.quantile(0.75) if sales_series is not None else 0
    lowrate_thresh = df['good_rate'].median() - 0.05 if 'good_rate' in df.columns else None
    for _, r in df.iterrows():
        row = []
        # 价位段
        row.append(f"价位:{r['band']}")
        # 内存
        if r.get('ram_gb') >= 16:
            row.append('内存:16GB及以上')
        elif r.get('ram_gb') >= 12:
            row.append('内存:12GB')
        else:
            row.append('内存:8GB及以下')
        # 电池
        if pd.notna(r.get('battery_mah')) and r['battery_mah'] >= 6500:
            row.append('大电池')
        # 主摄
        if pd.notna(r.get('main_mp')) and r['main_mp'] >= 200:
            row.append('影像旗舰')
        # 刷新率
        if pd.notna(r.get('refresh_hz')):
            if r['refresh_hz'] >= 144:
                row.append('超高刷')
            elif r['refresh_hz'] >= 120:
                row.append('高刷')
        # 聚类画像
        if isinstance(r.get('cluster_name'), str) and len(r['cluster_name']):
            row.append(f"画像:{r['cluster_name']}")
        # 评论主题信号
        if pd.notna(r.get('perf_kw_ratio')) and r['perf_kw_ratio'] > 0.35:
            row.append('评论:性能关注高')
        if pd.notna(r.get('camera_kw_ratio')) and r['camera_kw_ratio'] > 0.35:
            row.append('评论:影像关注高')
        if pd.notna(r.get('screen_kw_ratio')) and r['screen_kw_ratio'] > 0.3:
            row.append('评论:屏幕关注高')
        if pd.notna(r.get('service_kw_ratio')) and r['service_kw_ratio'] > 0.25:
            row.append('评论:服务关注高')
        # 目标项
        cond_sales = (
            ('eval_count' in df.columns and pd.notna(r.get('eval_count')) and r['eval_count'] >= sales_thresh) or
            ('sales' in df.columns and pd.notna(r.get('sales')) and r['sales'] >= sales_thresh)
        )
        if cond_sales:
            row.append('销量:高销量')
        if lowrate_thresh is not None and pd.notna(r.get('good_rate')) and r['good_rate'] <= lowrate_thresh:
            row.append('评价:偏低')
        items.append(row)
    return items

def one_hot(items):
    all_items = sorted(set(i for row in items for i in row))
    data = []
    for row in items:
        s = set(row)
        data.append({k: int(k in s) for k in all_items})
    return pd.DataFrame(data)

def mine_rules(df, min_support=0.15, min_conf=0.6):
    items = to_items(df)
    oh = one_hot(items)
    freq = apriori(oh.astype(bool), min_support=min_support, use_colnames=True)
    rules = association_rules(freq, metric='confidence', min_threshold=min_conf)
    rules['ante'] = rules['antecedents'].apply(lambda s: ' + '.join(sorted(list(s))))
    rules['cons'] = rules['consequents'].apply(lambda s: ' + '.join(sorted(list(s))))
    rules = rules.sort_values(['lift','confidence'], ascending=False)
    rules.to_csv(OUTPUT_DIR / 'apriori_rules_all.csv', encoding='utf-8-sig', index=False)
    sales = rules[rules['consequents'].apply(lambda s: '销量:高销量' in s)]
    lowrate = rules[rules['consequents'].apply(lambda s: '评价:偏低' in s)]
    sales.to_csv(OUTPUT_DIR / 'apriori_rules_target_sales.csv', encoding='utf-8-sig', index=False)
    lowrate.to_csv(OUTPUT_DIR / 'apriori_rules_target_lowrating.csv', encoding='utf-8-sig', index=False)
    uniq = sales.copy()
    uniq['lift_round'] = uniq['lift'].round(6)
    uniq = uniq.drop_duplicates(subset=['lift_round'])
    uniq[['ante','cons','support','confidence','lift']].to_csv(OUTPUT_DIR / 'apriori_sales_rules_unique_lift.csv', encoding='utf-8-sig', index=False)
    sales_nodup = sales.sort_values(['lift','confidence','support'], ascending=False).drop_duplicates(subset=['ante'])
    sales_nodup[['ante','cons','support','confidence','lift']].to_csv(OUTPUT_DIR / 'apriori_sales_rules_nodup.csv', encoding='utf-8-sig', index=False)
    scored = sales_nodup.copy()
    scored['lift_rank'] = scored['lift'].rank(method='dense', ascending=False)
    scored['conf_rank'] = scored['confidence'].rank(method='dense', ascending=False)
    scored['sup_rank'] = scored['support'].rank(method='dense', ascending=False)
    # 综合评分（权重可按业务偏好调整）：提升度0.6、置信度0.3、支持度0.1
    scored['score'] = 0.6*scored['lift_rank'] + 0.3*scored['conf_rank'] + 0.1*scored['sup_rank']
    scored['score_norm'] = scored['score'] / (scored['score'].max() if scored['score'].max() > 0 else 1)
    top = scored.sort_values('score_norm', ascending=False).head(15)
    if len(top) > 0:
        plt.figure(figsize=(12,6))
        vals = top[['ante','score_norm','lift','confidence','support']].iloc[::-1]
        plt.barh(range(len(vals)), vals['score_norm'], color='#4C78A8')
        yticks = [f"{a}" for a in vals['ante']]
        plt.yticks(range(len(vals)), yticks)
        for i, (x, l, c, s) in enumerate(zip(vals['score_norm'], vals['lift'], vals['confidence'], vals['support'])):
            plt.text(x + 0.02, i, f"lift={l:.2f}  conf={c:.2f}  sup={s:.2f}", va='center', fontsize=9)
        plt.xlim(0, 1.15)
        plt.xlabel('综合评分（归一化，权重: lift0.6 / conf0.3 / supp0.1）')
        plt.title('指向高销量的前15条组合规则（综合评分排序，去重）')
        plt.tight_layout()
        plt.savefig(OUTPUT_DIR / 'apriori_sales_rules_top.png', dpi=200)
        plt.figure(figsize=(8,6))
        sales_plot = sales.copy()
        sales_plot['ante_len'] = sales_plot['antecedents'].apply(lambda s: len(s))
        rng = np.random.default_rng(42)
        # 轻微抖动避免多个规则点完全重叠（仅用于可视化，不影响数值）
        conf_j = sales_plot['confidence'].to_numpy() + rng.uniform(-0.01, 0.01, size=len(sales_plot))
        lift_j = sales_plot['lift'].to_numpy() + rng.uniform(-0.05, 0.05, size=len(sales_plot))
        sc = plt.scatter(conf_j, lift_j, s=600*sales_plot['support'], alpha=0.6, c=sales_plot['ante_len'], cmap='viridis', edgecolors='k', linewidths=0.3)
        cbar = plt.colorbar(sc)
        cbar.set_label('前件项数')
        plt.xlabel('置信度')
        plt.ylabel('提升度')
        plt.title('高销量规则的置信度-提升度分布（点大小=支持度，颜色=前件项数）')
        plt.grid(True, linestyle='--', alpha=0.3)
        plt.tight_layout()
        plt.savefig(OUTPUT_DIR / 'apriori_sales_rules_scatter.png', dpi=200)

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--min_support', type=float, default=0.1)
    parser.add_argument('--min_conf', type=float, default=0.6)
    args = parser.parse_args()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    df = load_base()
    mine_rules(df, args.min_support, args.min_conf)

