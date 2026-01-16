from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# 词云图：展示评论高频词
# - 优先使用已清洗的tokens；若无tokens则对clean_review做分词
# - 去除常见停用词与无意义词，生成中文词云图片

DATA_DIR = Path(r"C:\Users\amnesia\Desktop\大三上\商务数据分析")
OUTPUT_DIR = Path("output")

def load_texts():
    texts = []
    for p in DATA_DIR.glob('cleaned_*.csv'):
        try:
            df = pd.read_csv(p, encoding='utf-8')
        except Exception:
            try:
                df = pd.read_csv(p, encoding='GB18030')
            except Exception:
                continue
        if 'tokens' in df.columns:
            def to_words(x):
                s = str(x)
                if s.startswith('['):
                    try:
                        import ast
                        arr = ast.literal_eval(s)
                        return [str(w) for w in arr]
                    except Exception:
                        return s.split()
                return s.split()
            for ts in df['tokens'].apply(to_words):
                texts.extend(ts)
        else:
            # fallback: simple split or jieba
            col = df.get('clean_review', pd.Series([], dtype=str)).astype(str)
            try:
                import jieba
                for s in col:
                    texts.extend(list(jieba.cut(s)))
            except Exception:
                for s in col:
                    texts.extend(s.split())
    return texts

def build_wordcloud(words):
    from collections import Counter
    cnt = Counter(words)
    stop = set(['手机','小米','红米','就是','这个','一个','感觉','产品','东西','用户','真的','可以','非常','还是','然后','因为','还有','以及','但是','以及','我们','他们','自己','还有','有点','有些','有时候','的话'])
    freq = {k: v for k, v in cnt.items() if k.strip() and k not in stop and len(k) > 1}
    font_paths = [r'C:\Windows\Fonts\msyh.ttc', r'C:\Windows\Fonts\simhei.ttf']
    font_path = None
    for fp in font_paths:
        if Path(fp).exists():
            font_path = fp
            break
    from wordcloud import WordCloud
    wc = WordCloud(width=1200, height=800, background_color='white', font_path=font_path, max_words=500, colormap='tab20')
    img = wc.generate_from_frequencies(freq)
    plt.figure(figsize=(10,7))
    plt.imshow(img, interpolation='bilinear')
    plt.axis('off')
    plt.tight_layout()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    plt.savefig(OUTPUT_DIR / 'review_wordcloud.png', dpi=200)

if __name__ == '__main__':
    words = load_texts()
    build_wordcloud(words)

