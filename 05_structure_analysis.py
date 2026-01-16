from pathlib import Path
# 结构分析：价位段销量构成与竞争强度
# - 从Excel与评论数据汇总机型价格；若无销量字段，以评论数量作为销量代理
# - 划分价位段，生成饼图与堆叠柱图，并计算CR1/CR3等竞争指标
# - 输出数据：structure_price_band_summary.csv / composition.csv / competition.csv 及图片
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

DATA_DIR = Path(r"C:\Users\amnesia\Desktop\大三上\商务数据分析")
OUTPUT_DIR = Path("output")

plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei']
plt.rcParams['axes.unicode_minus'] = False

PRICE_BINS = [0, 1500, 2000, 2500, 3000, 3500, 4000, np.inf]
PRICE_LABELS = ['0-1499', '1500-1999', '2000-2499', '2500-2999', '3000-3499', '3500-3999', '4000+']

def find_col(df, candidates):
    cols = {c.lower(): c for c in df.columns}
    for cand in candidates:
        for c in cols:
            if cand.lower() in c:
                return cols[c]
    return None

def read_excel_sheets(path):
    try:
        x = pd.read_excel(path, sheet_name=None)
        return list(x.values())
    except Exception:
        return []

def _normalize_model_name(s):
    if pd.isna(s):
        return None
    s = str(s)
    for rep in ['REDMI', 'Redmi', 'XIAOMI', 'Xiaomi', '小米', ' ' , '_']:
        s = s.replace(rep, '')
    return s.lower()

def _extract_price_value(x):
    if pd.isna(x):
        return np.nan
    s = str(x)
    s = s.replace(',', '')
    import re
    m = re.findall(r"\d+\.?\d*", s)
    if not m:
        return np.nan
    return float(m[0])

def collect_from_excel():
    frames = []
    for p in list(DATA_DIR.glob('*.xlsx')) + list(DATA_DIR.glob('*.xls')):
        for df in read_excel_sheets(p):
            if df is None or df.empty:
                continue
            df = df.copy()
            df.columns = [str(c).strip() for c in df.columns]
            if '字段' in df.columns:
                sub = df[df['字段'].astype(str).str.contains('价')]
                if sub.empty:
                    continue
                model_cols = [c for c in df.columns if c not in ['类别', '字段']]
                long = sub.melt(id_vars=['类别', '字段'], value_vars=model_cols, var_name='model', value_name='price')
                long['price'] = long['price'].apply(_extract_price_value)
                long = long[['model', 'price']].dropna()
                frames.append(long)
                continue
            price_col = find_col(df, ['价格', '售价', 'price', '价'])
            sales_col = find_col(df, ['销量', '累计销量', '总销量', 'sales', '成交'])
            model_col = find_col(df, ['型号', '机型', 'model', '名称', '商品', '产品'])
            brand_col = find_col(df, ['品牌', 'brand'])
            if price_col is None or model_col is None:
                continue
            tmp = df[[model_col, price_col] + ([sales_col] if sales_col else []) + ([brand_col] if brand_col else [])].copy()
            tmp.rename(columns={model_col: 'model', price_col: 'price'}, inplace=True)
            if sales_col:
                tmp.rename(columns={sales_col: 'sales'}, inplace=True)
            if brand_col:
                tmp.rename(columns={brand_col: 'brand'}, inplace=True)
            tmp['price'] = pd.to_numeric(tmp['price'], errors='coerce')
            if 'sales' in tmp.columns:
                tmp['sales'] = pd.to_numeric(tmp['sales'], errors='coerce')
            frames.append(tmp)
    if not frames:
        return pd.DataFrame(columns=['model', 'price', 'sales', 'brand'])
    out = pd.concat(frames, ignore_index=True)
    out['model'] = out['model'].apply(lambda x: str(x).strip())
    if 'brand' not in out.columns:
        out['brand'] = '小米'
    out = out.drop_duplicates(subset=['model']).dropna(subset=['price'])
    return out

def collect_proxy_from_reviews(price_by_model):
    from glob import glob
    import os
    counts = []
    debug = []
    for p in DATA_DIR.glob('cleaned_*.csv'):
        try:
            df = pd.read_csv(p, encoding='utf-8')
            
        except Exception:
            try:
                df = pd.read_csv(p, encoding='GB18030')
            except Exception:
                debug.append({'file': p.name, 'status': 'fail'})
                continue
        model = p.stem.replace('cleaned_', '')
        model = _normalize_model_name(model)
        counts.append({'model': model, 'reviews': len(df)})
        debug.append({'file': p.name, 'status': 'ok', 'rows': len(df)})
    if not counts:
        return pd.DataFrame()
    cdf = pd.DataFrame(counts)
    pbm = price_by_model.copy()
    pbm['model'] = pbm['model'].apply(_normalize_model_name)
    merged = cdf.merge(pbm[['model', 'price']], on='model', how='left')
    out_dir = OUTPUT_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    merged.to_csv(out_dir / 'merged_reviews_price_debug.csv', encoding='utf-8-sig', index=False)
    pd.DataFrame(debug).to_csv(out_dir / 'reviews_read_status.csv', encoding='utf-8-sig', index=False)
    merged['sales'] = merged['reviews']
    return merged[['model', 'price', 'sales']]

def build_dataset():
    excel_df = collect_from_excel()
    excel_df = excel_df.dropna(subset=['model', 'price'])
    excel_df.to_csv(OUTPUT_DIR / 'excel_prices_raw.csv', encoding='utf-8-sig', index=False)
    if 'sales' not in excel_df.columns or excel_df['sales'].dropna().sum() == 0:
        proxy_df = collect_proxy_from_reviews(excel_df[['model', 'price']].drop_duplicates())
        if proxy_df.empty:
            raise SystemExit('缺失销量字段且无法通过评论数量构建代理数据')
        proxy_df['brand'] = '小米'
        return proxy_df
    return excel_df[['model', 'price', 'sales', 'brand']]

def compute_bands(df):
    df = df.copy()
    df['band'] = pd.cut(df['price'], bins=PRICE_BINS, labels=PRICE_LABELS, include_lowest=True, right=False)
    df = df.dropna(subset=['band'])
    return df

def make_pie(summary):
    plt.figure(figsize=(8, 8))
    vals = summary['sales'].values
    labels = summary['band'].values
    pct = [f"{v/sum(vals):.1%}" for v in vals]
    wedges, texts = plt.pie(vals, labels=labels, autopct=None, startangle=90)
    for i, w in enumerate(wedges):
        ang = (w.theta2 + w.theta1) / 2
        plt.text(np.cos(np.deg2rad(ang))*0.7, np.sin(np.deg2rad(ang))*0.7, pct[i], ha='center', va='center')
    plt.title('价位段占比（销量）')
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / 'structure_price_band_pie.png', dpi=200)

def make_stacked(df):
    total_by_model = df.groupby('model')['sales'].sum().sort_values(ascending=False)
    top_models = total_by_model.head(8).index.tolist()
    df['model2'] = df['model'].where(df['model'].isin(top_models), '其他')
    comp = df.groupby(['band', 'model2'])['sales'].sum().reset_index()
    pivot = comp.pivot(index='band', columns='model2', values='sales').fillna(0)
    pivot = pivot.loc[PRICE_LABELS]
    plt.figure(figsize=(12, 7))
    pivot.plot(kind='bar', stacked=True, colormap='tab20', width=0.8)
    plt.title('不同价位段内机型构成（堆叠）')
    plt.xlabel('价位段')
    plt.ylabel('销量')
    plt.legend(title='机型', bbox_to_anchor=(1.02, 1), loc='upper left')
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / 'structure_price_band_stacked.png', dpi=200)
    pivot.to_csv(OUTPUT_DIR / 'structure_price_band_composition.csv', encoding='utf-8-sig')

def competition_metrics(df):
    rows = []
    for band, g in df.groupby('band'):
        total = g['sales'].sum()
        by_model = g.groupby('model')['sales'].sum().sort_values(ascending=False)
        n_models = (by_model > 0).sum()
        top1 = by_model.iloc[0] / total if total > 0 and len(by_model) > 0 else np.nan
        top3 = by_model.iloc[:3].sum() / total if total > 0 else np.nan
        rows.append({'band': band, 'total_sales': total, 'models': int(n_models), 'cr1': top1, 'cr3': top3})
    met = pd.DataFrame(rows).sort_values('band')
    met.to_csv(OUTPUT_DIR / 'structure_price_band_competition.csv', encoding='utf-8-sig', index=False)
    return met

def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    df = build_dataset()
    df = df.dropna(subset=['price'])
    df = compute_bands(df)
    df[['model','price','sales','band']].to_csv(OUTPUT_DIR / 'structure_price_model_prices.csv', encoding='utf-8-sig', index=False)
    summary = df.groupby('band')['sales'].sum().reset_index()
    summary.to_csv(OUTPUT_DIR / 'structure_price_band_summary.csv', encoding='utf-8-sig', index=False)
    make_pie(summary)
    make_stacked(df)
    competition_metrics(df)

if __name__ == '__main__':
    main()

