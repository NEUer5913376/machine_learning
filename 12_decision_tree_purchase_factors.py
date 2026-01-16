from pathlib import Path
import pandas as pd
import numpy as np
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
from sklearn.preprocessing import StandardScaler
from sklearn.inspection import permutation_importance
from sklearn.metrics import make_scorer, f1_score
import argparse
import matplotlib.pyplot as plt
import seaborn as sns
import ast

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
    return df[['norm','price']]

def read_specs():
    df = pd.read_csv(OUTPUT_DIR / 'comparison_specs_dataset.csv')
    return df[['norm','model','band','main_mp','ram_gb','rom_gb','refresh_hz','battery_mah']]

def read_reviews_features():
    rows = []
    promo_kw = ['旗舰','Pro','超大杯','大师','影像','强劲','体验','质感','徕卡']
    discount_kw = ['优惠','活动','降价','保价','券','折扣','满减','返现','促销','618','双11']
    perf_kw = ['性能','流畅','不卡顿','游戏','帧','散热','发烫']
    camera_kw = ['拍照','相机','清晰','色彩','夜景','徕卡']
    screen_kw = ['屏幕','亮度','刷新率','显示','护眼']
    price_kw = ['性价比','价格','实惠','优惠','活动']
    service_kw = ['物流','快递','包装','客服','服务']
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
        text_series = None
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
            text_series = df['tokens'].apply(to_text)
        else:
            text_series = df.get('clean_review', pd.Series([], dtype=str)).astype(str)
        def hit_ratio(kws):
            return text_series.apply(lambda s: any(k in s for k in kws)).mean() if len(text_series) else 0.0
        promo_hit = hit_ratio(promo_kw)
        discount_hit = hit_ratio(discount_kw)
        perf_hit = hit_ratio(perf_kw)
        camera_hit = hit_ratio(camera_kw)
        screen_hit = hit_ratio(screen_kw)
        price_hit = hit_ratio(price_kw)
        service_hit = hit_ratio(service_kw)
        sent = pd.to_numeric(df.get('sentiment'), errors='coerce')
        lab = pd.to_numeric(df.get('label'), errors='coerce')
        good_rate = np.nan
        if sent is not None and sent.notna().any():
            good_rate = (sent > 0.5).mean()
        if (pd.isna(good_rate) or good_rate == 0) and lab is not None and lab.notna().any():
            good_rate = (lab == 1).mean()
        dates = pd.to_datetime(df.get('date'), errors='coerce')
        is_new = 0
        if dates.notna().any():
            mx = dates.max()
            med = dates.median()
            if pd.notna(mx) and pd.notna(med):
                is_new = int(med >= (mx - pd.Timedelta(days=60)))
        rows.append({
            'norm': norm,
            'eval_count': n,
            'promo_kw_ratio': promo_hit,
            'discount_kw_ratio': discount_hit,
            'perf_kw_ratio': perf_hit,
            'camera_kw_ratio': camera_hit,
            'screen_kw_ratio': screen_hit,
            'price_kw_ratio': price_hit,
            'service_kw_ratio': service_hit,
            'is_new': is_new,
            'good_rate': good_rate
        })
    return pd.DataFrame(rows)

def build_dataset(highend_thresh=4000):
    specs = read_specs()
    prices = read_prices()
    rv = read_reviews_features()
    df = specs.merge(prices, on='norm', how='left').merge(rv, on='norm', how='left')
    df = df.dropna(subset=['price'])
    df['target_highend'] = (df['price'] >= highend_thresh).astype(int)
    return df

def train_and_export(df):
    feats = [
        'eval_count','good_rate','is_new',
        'promo_kw_ratio','discount_kw_ratio',
        'perf_kw_ratio','camera_kw_ratio','screen_kw_ratio','price_kw_ratio','service_kw_ratio',
        'main_mp','ram_gb','rom_gb','refresh_hz','battery_mah'
    ]
    feats = [f for f in feats if f in df.columns]
    X = df[feats].copy()
    for c in feats:
        X[c] = pd.to_numeric(X[c], errors='coerce')
    X = X.fillna(X.median(numeric_only=True))
    y = df['target_highend']
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.33, random_state=42, stratify=y)
    clf = DecisionTreeClassifier(max_depth=5, min_samples_leaf=2, class_weight='balanced', random_state=42)
    clf.fit(Xtr, ytr)
    ypred = clf.predict(Xte)
    rep = classification_report(yte, ypred, output_dict=True)
    pd.DataFrame(rep).to_csv(OUTPUT_DIR / 'decision_tree_report_metrics.csv', encoding='utf-8-sig')
    cn_map = {
        'eval_count': '评价数量',
        'good_rate': '好评率',
        'promo_kw_ratio': '推广语提及占比',
        'discount_kw_ratio': '促销词提及占比',
        'perf_kw_ratio': '性能词提及占比',
        'camera_kw_ratio': '影像词提及占比',
        'screen_kw_ratio': '屏幕词提及占比',
        'price_kw_ratio': '价格词提及占比',
        'service_kw_ratio': '服务词提及占比',
        'is_new': '是否新品',
        'main_mp': '主摄像素(MP)',
        'ram_gb': '内存(GB)',
        'rom_gb': '存储(GB)',
        'refresh_hz': '刷新率(Hz)',
        'battery_mah': '电池(mAh)'
    }
    imp = pd.DataFrame({'feature': [cn_map.get(f, f) for f in feats], 'importance': clf.feature_importances_}).sort_values('importance', ascending=False)
    imp.to_csv(OUTPUT_DIR / 'decision_tree_importances.csv', encoding='utf-8-sig', index=False)
    df_out = df[['model','band','price','target_highend'] + feats]
    df_out.to_csv(OUTPUT_DIR / 'decision_tree_dataset.csv', encoding='utf-8-sig', index=False)
    plt.figure(figsize=(10,6))
    sns.barplot(x='importance', y='feature', data=imp)
    plt.title('影响因素重要性（决策树）')
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / 'decision_tree_importances.png', dpi=200)
    plt.figure(figsize=(16,10))
    plot_tree(clf, feature_names=[cn_map.get(f, f) for f in feats], class_names=['非高端','高端'], filled=True, rounded=True, fontsize=10)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / 'decision_tree_tree.png', dpi=200)
    perm = permutation_importance(clf, Xte, yte, n_repeats=15, random_state=42, scoring=make_scorer(f1_score))
    perm_imp = pd.DataFrame({'feature': [cn_map.get(f, f) for f in feats], 'importance': perm.importances_mean}).sort_values('importance', ascending=False)
    perm_imp.to_csv(OUTPUT_DIR / 'decision_tree_importances_perm.csv', encoding='utf-8-sig', index=False)
    plt.figure(figsize=(10,6))
    sns.barplot(x='importance', y='feature', data=perm_imp)
    plt.title('影响因素重要性（置换重要性）')
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / 'decision_tree_importances_perm.png', dpi=200)

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--highend_thresh', type=float, default=4000)
    args = parser.parse_args()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    df = build_dataset(args.highend_thresh)
    train_and_export(df)

