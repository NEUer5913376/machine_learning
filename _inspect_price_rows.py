from pathlib import Path
import pandas as pd

DATA_DIR = Path(r"C:\Users\amnesia\Desktop\大三上\商务数据分析")

def main():
    f = DATA_DIR / '手机数据.xlsx'
    try:
        x = pd.read_excel(f, sheet_name=None)
    except Exception as e:
        print('error', e)
        return
    for name, df in x.items():
        print('sheet:', name)
        if '字段' not in df.columns:
            print('no 字段')
            continue
        sub = df[df['字段'].astype(str).str.contains('价')]
        print(sub.head(10))

if __name__ == '__main__':
    main()

