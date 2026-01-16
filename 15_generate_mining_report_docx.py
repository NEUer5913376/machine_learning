from pathlib import Path
import pandas as pd
from docx import Document
from docx.shared import Inches, Pt
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn

ROOT = Path('.')
OUTPUT_DIR = ROOT / 'output'
SCRIPTS_DIR = ROOT / 'scripts'

def add_heading(doc, text, level=1):
    h = doc.add_heading(text, level=level)
    h.alignment = WD_ALIGN_PARAGRAPH.LEFT

def add_para(doc, text):
    p = doc.add_paragraph(text)
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT

def add_picture(doc, filename, width_in=6.0, caption=None):
    path = OUTPUT_DIR / filename
    if path.exists():
        doc.add_picture(str(path), width=Inches(width_in))
        if caption:
            add_para(doc, caption)

def add_code(doc, file_path, start=None, end=None):
    p = doc.add_paragraph()
    p.add_run(f"代码：{file_path}")
    try:
        lines = Path(file_path).read_text(encoding='utf-8').splitlines()
    except Exception:
        lines = Path(file_path).read_text(errors='ignore').splitlines()
    if start is None:
        start = 0
    if end is None:
        end = min(len(lines), start + 50)
    block = '\n'.join(lines[start:end])
    doc.add_paragraph(block)

def section_intro(doc):
    add_heading(doc, '1 数据简介', level=1)
    status_csv = OUTPUT_DIR / 'reviews_read_status.csv'
    if status_csv.exists():
        st = pd.read_csv(status_csv)
        add_para(doc, f"评论数据文件数：{len(st)}；合计评论条数：{int(st['rows'].sum())}")
        add_para(doc, "预处理：统一编码UTF‑8/GB18030、规范机型名、提取RAM/ROM/日期/情感等字段；规格与价格来自Excel矩阵。")
    add_picture(doc, 'review_wordcloud.png', caption='评论词云（主题直观展示）')
    add_picture(doc, 'sentiment_distribution.png', caption='情感分布（直方+KDE）')

def section_methods(doc):
    add_heading(doc, '2 数据挖掘的目的及方法', level=1)
    add_para(doc, "目的：识别高销量的稳定参数组合与人群主题画像，用于产品规划与营销投放。")
    add_para(doc, "算法与原理：")
    add_para(doc, "(1) Apriori关联规则：support(A→B)=P(A∩B)、confidence=P(B|A)、lift=confidence/support(B)；以‘销量:高销量’为后件筛选规则")
    add_para(doc, "(2) K‑Means聚类：最小化簇内平方和J=∑||x−μ_k||²；用于产品参数与评论文本主题的分群")
    add_para(doc, "工具：Python；pandas、numpy、matplotlib、seaborn、mlxtend（Apriori）、scikit‑learn（KMeans/PCA/SVD）")

def section_process(doc):
    add_heading(doc, '3 数据挖掘过程', level=1)
    add_para(doc, "Apriori：事务项构造→One‑Hot→频繁项集→规则→按lift/confidence/support综合评分排序与去重；散点加入抖动避免重叠")
    add_code(doc, str(SCRIPTS_DIR / '13_apriori_rules.py'), 98, 151)
    add_para(doc, "产品K‑Means：规格与价格标准化→选K→聚类→PCA降维→画像命名与堆叠构成")
    add_code(doc, str(SCRIPTS_DIR / '09_kmeans_segmentation.py'), 95, 135)
    add_para(doc, "评论K‑Means：TF‑IDF向量化→自动选K→聚类→SVD降维可视化→按关键词规则给簇命名")
    add_code(doc, str(SCRIPTS_DIR / '10_review_kmeans.py'), 94, 129)

def section_results(doc):
    add_heading(doc, '4 数据挖掘结果', level=1)
    add_picture(doc, 'apriori_sales_rules_top.png', caption='Top‑15规则（综合评分排序，去重）')
    add_picture(doc, 'apriori_sales_rules_scatter.png', caption='规则置信度‑提升度分布（点大小=支持度，颜色=前件项数）')
    add_picture(doc, 'kmeans_segments_pca.png', caption='产品聚类PCA散点（画像×价位）')
    add_picture(doc, 'kmeans_segments_band_stacked.png', caption='聚类×价位段构成（堆叠）')
    add_picture(doc, 'review_kmeans_stacked.png', caption='机型评论主题聚类构成（堆叠）')
    add_picture(doc, 'review_kmeans_svd.png', caption='评论聚类SVD散点（两类主题分离）')
    add_para(doc, "合理性分析：Apriori规则集中在置信度0.60–0.67、提升度2.1–3.1；K‑Means簇在PCA/SVD空间可分离，轮廓系数用于选K。")
    add_para(doc, "实际意义：影像旗舰+16GB内存+大电池为高销量稳定组合；旗舰评论聚焦性能/影像，性价比机型聚焦价格/活动。")

def section_summary(doc):
    add_heading(doc, '5 实验总结与讨论', level=1)
    add_para(doc, "问题与解决：机型名不统一→规范化；规则重复与区分度不足→去重与综合评分+抖动；文本向量化稀疏→设min_df筛噪；簇数选择→轮廓系数与可视化联合判断。")
    add_para(doc, "不足：销量以评论数代理；关联规则为相关性非因果；主题命名依赖关键词；样本集中于小米系。")
    add_para(doc, "建议：高端线标准化‘影像+内存+续航’，中端线补齐影像并维持16GB；评论运营强化影像/续航场景，验证Top‑5规则的投放效果。")

def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    doc = Document()
    style = doc.styles['Normal']
    style.font.name = 'SimSun'
    style.font.size = Pt(12)
    try:
        style._element.rPr.rFonts.set(qn('w:eastAsia'), 'SimSun')
    except Exception:
        pass
    for i in range(1, 10):
        try:
            h = doc.styles[f'Heading {i}']
            h.font.name = 'SimSun'
            h.font.size = Pt(12)
            h._element.rPr.rFonts.set(qn('w:eastAsia'), 'SimSun')
        except Exception:
            continue
    add_heading(doc, '数据挖掘实验报告（Apriori & K‑Means）', level=0)
    section_intro(doc)
    section_methods(doc)
    section_process(doc)
    section_results(doc)
    section_summary(doc)
    out_path = OUTPUT_DIR / 'data_mining_report.docx'
    doc.save(str(out_path))
    print(f'Report saved to {out_path}')

if __name__ == '__main__':
    main()

