from pathlib import Path
import pandas as pd

DATA_DIR = Path(r"C:\Users\amnesia\Desktop\大三上\商务数据分析")

def main():
    files = list(DATA_DIR.glob('*.xlsx')) + list(DATA_DIR.glob('*.xls'))
    print('files:', [f.name for f in files])
    for f in files:
        try:
            x = pd.read_excel(f, sheet_name=None)
            print('\n==', f.name)
            for name, df in x.items():
                print('sheet:', name)
                print('columns:', list(map(str, df.columns)))
                print(df.head(3))
        except Exception as e:
            print('error reading', f.name, e)

if __name__ == '__main__':
    main()

