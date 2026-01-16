from pathlib import Path
import pandas as pd
from docx import Document
from docx.shared import Inches, Pt
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn

# 生成Word实验报告：整合数据简介、目的、方法过程、结果、总结讨论
# - 自动读取output目录已有CSV与图片，插入图表与关键代码段
# - 输出到 output/business_analysis_report.docx

ROOT = Path('.')
OUTPUT_DIR = ROOT / 'output'
SCRIPTS_DIR = ROOT / 'scripts'

def add_heading(doc, text, level=1):
    h = doc.add_heading(text, level=level)
    h.alignment = WD_ALIGN_PARAGRAPH.LEFT

def add_para(doc, text):
    p = doc.add_paragraph(text)
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT

def add_picture_if_exists(doc, filename, width_in=6.0, caption=None):
    path = OUTPUT_DIR / filename
    if path.exists():
        doc.add_picture(str(path), width=Inches(width_in))
        if caption:
            add_para(doc, caption)

def add_code_block(doc, file_path, start=None, end=None):
    p = doc.add_paragraph()
    p.add_run(f"代码：{file_path}")
    try:
        lines = Path(file_path).read_text(encoding='utf-8').splitlines()
    except Exception:
        lines = Path(file_path).read_text(errors='ignore').splitlines()
    if start is None:
        start = 0
    if end is None:
        end = min(len(lines), start + 40)
    block = '\n'.join(lines[start:end])
    doc.add_paragraph(block)

def section_data_intro(doc):
    add_heading(doc, '1 预处理后的数据简介', level=1)
    status_csv = OUTPUT_DIR / 'reviews_read_status.csv'
    if status_csv.exists():
        st = pd.read_csv(status_csv)
        total_rows = int(st['rows'].sum())
        files = len(st)
        add_para(doc, f"评论数据文件数：{files}；合计评论条数：{total_rows}")
        add_para(doc, "数据形式：CSV，主要字段包含 tokens/clean_review、date、sentiment、ram、rom、has_reply 等；规格与价格来自Excel表")
        add_para(doc, "实际意义：为价位—参数—用户关注—销量代理的闭环分析提供样本与特征基础")
    add_picture_if_exists(doc, 'review_wordcloud.png', caption='评论词云（高频主题词）')

def section_purpose(doc):
    add_heading(doc, '2 数据统计分析的目的', level=1)
    add_para(doc, "背景：智能手机市场机型密集、配置迭代快，需要验证价位结构、关键参数组合与用户关注，以指导产品与营销。")
    add_para(doc, "目标：构建“价位—参数—用户关注—销量”的闭环度量，输出可落地的配置与运营策略。")
    add_para(doc, "角度：描述性统计、结构分析、对比分析、聚类分析、主题模型、关联规则等。预期：识别高销量相关组合与人群画像，明确价位段机会")

def section_methods(doc):
    add_heading(doc, '3 数据统计分析方法及过程', level=1)
    add_para(doc, "工具与软件包：Python 3.12；pandas、numpy、matplotlib、seaborn、scikit‑learn、wordcloud；IDE运行与终端截图。")
    add_para(doc, "关键模型与原理：")
    add_para(doc, "(1) 描述性统计：直方图/KDE、时间序列滚动均线")
    add_para(doc, "(2) 结构分析：价位分段与CR1/CR3竞争指标")
    add_para(doc, "(3) 对比分析：Z得分归一并求和的综合性能指数；雷达图统一评价方向")
    add_para(doc, "(4) 主题模型：LDA主题—关键词命名")
    add_code_block(doc, str(SCRIPTS_DIR / '06_comparison_analysis.py'), 180, 230)
    add_code_block(doc, str(SCRIPTS_DIR / '05_structure_analysis.py'), 137, 198)
    add_code_block(doc, str(SCRIPTS_DIR / '01_sentiment_distribution.py'), 36, 60)
    add_code_block(doc, str(SCRIPTS_DIR / '08_review_lda.py'), 34, 85)

def section_results(doc):
    add_heading(doc, '4 数据统计分析结果', level=1)
    add_para(doc, "核心结论：高销量集中于4000+与2500–2999；影像旗舰+16GB内存+大电池组合与高销量稳定共现；旗舰评论更聚焦性能/影像，性价比机型更关注价格。")
    add_picture_if_exists(doc, 'ram_distribution.png', caption='内存容量分布（柱状）')
    add_picture_if_exists(doc, 'rom_distribution.png', caption='存储容量分布（柱状）')
    add_picture_if_exists(doc, 'reviews_over_time.png', caption='评论数量时间趋势（折线+7日均线）')
    add_picture_if_exists(doc, 'sentiment_distribution.png', caption='评论情感分布（直方+KDE）')
    add_picture_if_exists(doc, 'structure_price_band_pie.png', caption='价位段销量占比（饼图）')
    add_picture_if_exists(doc, 'comparison_box_perf.png', caption='各价位段综合性能指数（箱线图）')
    add_picture_if_exists(doc, 'comparison_box_weight.png', caption='各价位段重量分布（箱线图）')
    add_picture_if_exists(doc, 'review_lda_dominant_topic.png', caption='机型主导主题分布（LDA）')

def section_summary(doc):
    add_heading(doc, '5 实验总结与讨论', level=1)
    add_para(doc, "问题与解决：Excel价格合并失败→统一机型名规范；饼图缺失→过滤缺失价格；像素换算错误→修正万像素×0.01；数据评估为0→重聚合评论计数；图表区分度不足→统一评价标准与归一化、优化标注。")
    add_para(doc, "不足与讨论：销量以评论数代理存在偏差；规则为相关性非因果；主题命名依赖关键词可能对跨语境敏感；样本集中于小米系，跨品牌外推需谨慎。")
    add_para(doc, "收获与建议：明确高销量相关组合与人群画像；建议高端线标准化影像+内存+续航，中端线补齐影像点位并维持16GB；建议运营侧引导影像/续航场景评论以增强稳定规则。")

def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    doc = Document()
    # 设置全局字体为宋体、字号为小四（12pt）
    style = doc.styles['Normal']
    style.font.name = 'SimSun'
    style.font.size = Pt(12)
    try:
        style._element.rPr.rFonts.set(qn('w:eastAsia'), 'SimSun')
    except Exception:
        pass
    # 同步各级标题样式
    for i in range(1, 10):
        try:
            h = doc.styles[f'Heading {i}']
            h.font.name = 'SimSun'
            h.font.size = Pt(12)
            h._element.rPr.rFonts.set(qn('w:eastAsia'), 'SimSun')
        except Exception:
            continue
    add_heading(doc, '商务数据分析实验报告（小米/Redmi）', level=0)
    section_data_intro(doc)
    section_purpose(doc)
    section_methods(doc)
    section_results(doc)
    section_summary(doc)
    out_path = OUTPUT_DIR / 'business_analysis_report.docx'
    doc.save(str(out_path))
    print(f'Report saved to {out_path}')

if __name__ == '__main__':
    main()
