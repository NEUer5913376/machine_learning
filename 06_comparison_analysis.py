from pathlib import Path
# 对比分析：不同价位段关键参数差异与综合性能指数
# - 从Excel解析规格（电池/主摄/刷新率/亮度/充电等），合并价格与RAM/ROM众数
# - 以Z得分归一并求和得到综合性能指数；箱线图展示价位段差异
# - 雷达图统一评价方向（轻薄度=最大重量-重量），做0-1归一化对比
# - 输出：comparison_box_*.png / comparison_radar.png / comparison_perf_index.csv
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

DATA_DIR = Path(r"C:\Users\amnesia\Desktop\大三上\商务数据分析")
OUTPUT_DIR = Path("output")

plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei']
plt.rcParams['axes.unicode_minus'] = False

PRICE_BINS = [0, 1500, 2000, 3000, 4000, np.inf]
PRICE_LABELS = ['≤1499', '1500-1999', '2000-2999', '3000-3999', '4000+']

def norm_model(s):
    s = str(s)
    for rep in ['REDMI', 'Redmi', 'XIAOMI', 'Xiaomi', '小米', ' ', '_']:
        s = s.replace(rep, '')
    return s.lower()

def read_excel_sheets(path):
    try:
        x = pd.read_excel(path, sheet_name=None)
        return list(x.values())
    except Exception:
        return []

def extract_number_with_units(val):
    if pd.isna(val):
        return np.nan
    s = str(val)
    import re
    # handle 亿/万 像素
    if '像素' in s or '摄' in s:
        m_yi = re.findall(r"(\d+\.?\d*)\s*亿", s)
        if m_yi:
            return float(m_yi[0]) * 100.0  # 1亿≈100MP
    m_wan = re.findall(r"(\d+\.?\d*)\s*万", s)
    if m_wan:
        return float(m_wan[0]) * 0.01   # 5000万≈50MP
    # general numeric
    s = s.replace(',', '')
    m = re.findall(r"\d+\.?\d*", s)
    if not m:
        return np.nan
    return float(m[0])

def parse_specs_from_excel():
    frames = []
    for p in list(DATA_DIR.glob('*.xlsx')) + list(DATA_DIR.glob('*.xls')):
        for df in read_excel_sheets(p):
            if df is None or df.empty:
                continue
            if '字段' not in df.columns:
                continue
            df = df.copy()
            df.columns = [str(c).strip() for c in df.columns]
            model_cols = [c for c in df.columns if c not in ['类别', '字段']]
            long = df.melt(id_vars=['类别', '字段'], value_vars=model_cols, var_name='model', value_name='value')
            long['model'] = long['model'].astype(str).str.strip()
            long['norm'] = long['model'].apply(norm_model)
            frames.append(long)
    if not frames:
        return pd.DataFrame()
    specs = pd.concat(frames, ignore_index=True)
    # map fields
    def field_tag(s):
        s = str(s)
        if any(k in s for k in ['重量','机身重量','重']):
            return 'weight_g'
        if any(k in s for k in ['电池','容量','mAh','电池容量']):
            return 'battery_mah'
        if any(k in s for k in ['屏幕尺寸','尺寸','英寸']):
            return 'screen_inch'
        if any(k in s for k in ['刷新率','Hz']):
            return 'refresh_hz'
        if any(k in s for k in ['主摄','像素','摄像头']):
            return 'main_mp'
        if any(k in s for k in ['CPU','处理器频率','频率','GHz']):
            return 'cpu_freq_ghz'
        if any(k in s for k in ['充电','快充','W','瓦']):
            return 'charge_w'
        if any(k in s for k in ['亮度','nit','尼特','峰值']):
            return 'brightness_nit'
        if any(k in s for k in ['厚度','机身厚度','mm']):
            return 'thickness_mm'
        if any(k in s for k in ['分辨率','K','1080p','1440p']):
            return 'resolution_rank'
        return None
    specs['tag'] = specs['字段'].apply(field_tag)
    specs = specs.dropna(subset=['tag'])
    def value_to_num(tag, val):
        if tag in ['weight_g','battery_mah','screen_inch','refresh_hz','main_mp','cpu_freq_ghz','charge_w','brightness_nit','thickness_mm']:
            return extract_number_with_units(val)
        # resolution ranking
        s = str(val)
        if tag == 'resolution_rank':
            s = s.upper()
            if '2K' in s or '1440P' in s:
                return 2.0
            if '1.5K' in s:
                return 1.5
            if '1080P' in s or 'FHD' in s:
                return 1.0
            return extract_number_with_units(val)
        return extract_number_with_units(val)
    specs['num'] = [value_to_num(t, v) for t, v in zip(specs['tag'], specs['value'])]
    pivot = specs.pivot_table(index='norm', columns='tag', values='num', aggfunc='max')
    pivot.reset_index(inplace=True)
    return pivot

def read_prices():
    # reuse previously exported price table if present, else parse
    price_path = OUTPUT_DIR / 'excel_prices_raw.csv'
    if price_path.exists():
        df = pd.read_csv(price_path)
        out = df[['model','price']].copy()
        out['norm'] = out['model'].apply(norm_model)
        return out
    # fallback parse
    frames = []
    for p in list(DATA_DIR.glob('*.xlsx')) + list(DATA_DIR.glob('*.xls')):
        for df in read_excel_sheets(p):
            if df is None or df.empty or '字段' not in df.columns:
                continue
            sub = df[df['字段'].astype(str).str.contains('价')]
            if sub.empty:
                continue
            model_cols = [c for c in df.columns if c not in ['类别', '字段']]
            long = sub.melt(id_vars=['类别','字段'], value_vars=model_cols, var_name='model', value_name='price')
            long['price'] = long['price'].apply(extract_number_with_units)
            long['norm'] = long['model'].apply(norm_model)
            frames.append(long[['model','norm','price']])
    if not frames:
        return pd.DataFrame(columns=['model','norm','price'])
    out = pd.concat(frames, ignore_index=True)
    out = out.dropna(subset=['price'])
    out = out.drop_duplicates(subset=['norm'])
    return out

def reviews_ram_rom():
    rows = []
    for p in DATA_DIR.glob('cleaned_*.csv'):
        try:
            df = pd.read_csv(p, encoding='utf-8')
        except Exception:
            try:
                df = pd.read_csv(p, encoding='GB18030')
            except Exception:
                continue
        df['ram'] = pd.to_numeric(df.get('ram'), errors='coerce')
        df['rom'] = pd.to_numeric(df.get('rom'), errors='coerce')
        mode_ram = df['ram'].mode(dropna=True)
        mode_rom = df['rom'].mode(dropna=True)
        ram = float(mode_ram.iloc[0]) if not mode_ram.empty else np.nan
        rom = float(mode_rom.iloc[0]) if not mode_rom.empty else np.nan
        model = p.stem.replace('cleaned_', '')
        rows.append({'norm': norm_model(model), 'ram_gb': ram, 'rom_gb': rom})
    return pd.DataFrame(rows)

def compute_bands(price_df):
    price_df = price_df.copy()
    price_df['band'] = pd.cut(price_df['price'], bins=PRICE_BINS, labels=PRICE_LABELS, include_lowest=True, right=False)
    return price_df

def build_dataset():
    specs = parse_specs_from_excel()
    prices = read_prices()
    mem = reviews_ram_rom()
    df = specs.merge(prices[['norm','price','model']], on='norm', how='left').merge(mem, on='norm', how='left')
    df['band'] = pd.cut(df['price'], bins=PRICE_BINS, labels=PRICE_LABELS, include_lowest=True, right=False)
    return df

def make_box_plots(df):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(10,6))
    sns.boxplot(data=df, x='band', y='weight_g', color='#4C78A8')
    plt.title('不同价位段的机身重量分布')
    plt.xlabel('价位段')
    plt.ylabel('重量(g)')
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / 'comparison_box_weight.png', dpi=200)

    # performance index: normalize selected metrics
    metrics = ['ram_gb','rom_gb','battery_mah','refresh_hz','main_mp']
    z = df[metrics].apply(lambda x: (x - x.mean())/x.std(ddof=0))
    perf = z.sum(axis=1)
    df2 = df.copy()
    df2['perf_index'] = perf
    plt.figure(figsize=(10,6))
    sns.boxplot(data=df2.dropna(subset=['perf_index']), x='band', y='perf_index', color='#F58518')
    plt.title('不同价位段的综合性能指数分布')
    plt.xlabel('价位段')
    plt.ylabel('综合性能指数(Z得分求和)')
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / 'comparison_box_perf.png', dpi=200)
    df2[['model','price','band','perf_index']].to_csv(OUTPUT_DIR / 'comparison_perf_index.csv', encoding='utf-8-sig', index=False)

def make_radar(df):
    bands = ['≤1499','2000-2999','4000+']
    feats_all = ['ram_gb','rom_gb','battery_mah','screen_inch','refresh_hz','main_mp','weight_g','charge_w','brightness_nit','resolution_rank']
    feats = [f for f in feats_all if f in df.columns]
    if not feats:
        return
    agg = df.groupby('band')[feats].mean().fillna(0)
    idxs = [b for b in bands if b in agg.index]
    if not idxs:
        return
    agg = agg.loc[idxs]
    # direction unify: larger is better
    if 'weight_g' in agg.columns:
        max_w = agg['weight_g'].max()
        agg['轻薄度'] = max_w - agg['weight_g']
        agg = agg.drop(columns=['weight_g'])
    # normalize 0-1
    mmin = agg.min().replace(np.inf, 0)
    mmax = agg.max().replace(-np.inf, 1)
    denom = (mmax - mmin)
    denom[denom == 0] = 1
    norm = (agg - mmin) / denom
    # chinese labels map
    label_map = {
        'ram_gb': '内存(GB)',
        'rom_gb': '存储(GB)',
        'battery_mah': '电池(mAh)',
        'screen_inch': '屏幕尺寸(英寸)',
        'refresh_hz': '刷新率(Hz)',
        'main_mp': '主摄(MP)',
        '轻薄度': '轻薄度',
        'charge_w': '充电功率(W)',
        'brightness_nit': '峰值亮度(nit)',
        'resolution_rank': '分辨率等级'
    }
    labels = [label_map.get(c, c) for c in norm.columns]
    angles = np.linspace(0, 2*np.pi, len(labels), endpoint=False)
    angles = np.concatenate([angles, [angles[0]]])
    plt.figure(figsize=(8,8))
    ax = plt.subplot(111, polar=True)
    for band in norm.index:
        vals = norm.loc[band].values
        vals = np.concatenate([vals, [vals[0]]])
        ax.plot(angles, vals, label=band)
        ax.fill(angles, vals, alpha=0.15)
    ax.set_thetagrids(angles[:-1] * 180/np.pi, labels)
    plt.title('价位段参数综合雷达图（统一评价标准，归一化均值）')
    plt.legend(loc='upper right', bbox_to_anchor=(1.25, 1.0))
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / 'comparison_radar.png', dpi=200)

def answer_questions(df):
    out = {}
    cam = df.groupby('band')['main_mp'].mean()
    perf = pd.read_csv(OUTPUT_DIR / 'comparison_perf_index.csv')
    perf_band = perf.groupby('band')['perf_index'].mean()
    out['camera_mean_by_band'] = cam.to_dict()
    out['perf_index_mean_by_band'] = perf_band.to_dict()
    ans_cam = '是' if cam.get('4000+', np.nan) > max(cam.drop('4000+', errors='ignore').fillna(0)) else '否'
    out['高端机摄影优势明显'] = ans_cam
    # 简易性价比：性能指数/价格
    perf_price = perf.copy()
    perf_price['score_per_price'] = perf_price['perf_index'] / perf_price['price']
    val = perf_price.groupby('band')['score_per_price'].mean().to_dict()
    out['性价比(性能/价格)均值'] = val
    pd.DataFrame({k:[v] for k,v in out.items()}).to_csv(OUTPUT_DIR / 'comparison_metrics.csv', encoding='utf-8-sig', index=False)

def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    df = build_dataset()
    df.to_csv(OUTPUT_DIR / 'comparison_specs_dataset.csv', encoding='utf-8-sig', index=False)
    make_box_plots(df)
    make_radar(df)
    answer_questions(df)

if __name__ == '__main__':
    main()

