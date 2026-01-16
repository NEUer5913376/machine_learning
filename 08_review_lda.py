from pathlib import Path
# LDA主题模型：从评论语料中学习主题并按关键词规则命名
# - 使用CountVectorizer生成词袋；LDA提取主题分布W、主题词H
# - 依据“性能/影像/续航/屏幕/价格/服务/做工/系统”等关键词命名主题
# - 导出机型主导主题分布与主题词表
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.decomposition import LatentDirichletAllocation
import matplotlib.pyplot as plt
import seaborn as sns

DATA_DIR = Path(r"C:\Users\amnesia\Desktop\大三上\商务数据分析")
OUTPUT_DIR = Path("output")

plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei']
plt.rcParams['axes.unicode_minus'] = False

def load_corpus():
    docs = []
    models = []
    for p in DATA_DIR.glob('cleaned_*.csv'):
        try:
            df = pd.read_csv(p, encoding='utf-8')
        except Exception:
            try:
                df = pd.read_csv(p, encoding='GB18030')
            except Exception:
                continue
        if 'tokens' in df.columns:
            text = df['tokens'].astype(str).apply(lambda s: ' '.join(eval(s) if s.startswith('[') else s.split()))
        else:
            text = df.get('clean_review', pd.Series([], dtype=str)).astype(str)
        docs.extend(text.tolist())
        models.extend([p.stem.replace('cleaned_','')]*len(text))
    return pd.DataFrame({'model': models, 'doc': docs})

def run_lda(df, n_topics=8):
    vec = CountVectorizer(token_pattern=r"[^\s]+", min_df=5)
    X = vec.fit_transform(df['doc'])
    lda = LatentDirichletAllocation(n_components=n_topics, random_state=42, learning_method='batch')
    W = lda.fit_transform(X)
    H = lda.components_
    vocab = np.array(vec.get_feature_names_out())
    def topic_name(words):
        s = ' '.join(words)
        rules = [
            ('性能/游戏', ['性能','流畅','不卡顿','游戏','帧','散热','发烫']),
            ('拍照/影像', ['拍照','相机','清晰','色彩','夜景','徕卡']),
            ('续航/充电', ['续航','电池','快充','充电']),
            ('屏幕/显示', ['屏幕','亮度','刷新率','显示','护眼']),
            ('价格/性价比', ['性价比','价格','实惠','优惠','活动']),
            ('物流/服务', ['物流','快递','包装','客服','服务']),
            ('做工/质感', ['做工','质感','外观','手感','工艺']),
            ('系统/MIUI', ['系统','MIUI','更新','优化','bug'])
        ]
        for lab, kws in rules:
            if any(k in s for k in kws):
                return lab
        return '/'.join(words[:3])
    names = []
    words_list = []
    for k in range(n_topics):
        idx = H[k].argsort()[::-1][:15]
        words = vocab[idx].tolist()
        words_list.append(words)
        names.append(topic_name(words))
    seen = {}
    uniq_names = []
    for nm in names:
        if nm not in seen:
            seen[nm] = 1
            uniq_names.append(nm)
        else:
            seen[nm] += 1
            uniq_names.append(f"{nm}-{seen[nm]}")
    pd.DataFrame({'topic': uniq_names, 'top_words': [' '.join(w) for w in words_list]}).to_csv(OUTPUT_DIR / 'review_lda_topics_named.csv', encoding='utf-8-sig', index=False)
    per_model = pd.DataFrame(W, columns=uniq_names)
    per_model['model'] = df['model'].values
    model_avg = per_model.groupby('model').mean()
    model_avg.to_csv(OUTPUT_DIR / 'review_lda_model_topic_dist.csv', encoding='utf-8-sig')
    dom = model_avg.idxmax(axis=1).value_counts()
    plt.figure(figsize=(10,6))
    sns.barplot(x=dom.index, y=dom.values)
    plt.title('机型主导主题分布')
    plt.xlabel('主题')
    plt.ylabel('机型数量')
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / 'review_lda_dominant_topic.png', dpi=200)

if __name__ == '__main__':
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    df = load_corpus()
    run_lda(df, n_topics=8)
