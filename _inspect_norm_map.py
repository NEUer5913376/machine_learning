import pandas as pd
from pathlib import Path

def norm(s):
    s = str(s)
    for rep in ['REDMI', 'Redmi', 'XIAOMI', 'Xiaomi', '小米', ' ', '_']:
        s = s.replace(rep, '')
    return s.lower()

def main():
    base = Path('output')
    excel = pd.read_csv(base / 'excel_prices_raw.csv')
    excel['norm'] = excel['model'].apply(norm)
    print('excel models:', excel[['model','norm']].to_string(index=False))
    import os
    import pathlib
    data_dir = Path(r"C:\Users\amnesia\Desktop\大三上\商务数据分析")
    rows = []
    for p in data_dir.glob('cleaned_*.csv'):
        m = p.stem.replace('cleaned_', '')
        rows.append({'stem': m, 'norm': norm(m)})
    stems = pd.DataFrame(rows)
    print('csv stems:', stems.to_string(index=False))

if __name__ == '__main__':
    main()

