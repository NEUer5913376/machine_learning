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
    data_dir = Path(r"C:\Users\amnesia\Desktop\大三上\商务数据分析")
    rows = []
    for p in data_dir.glob('cleaned_*.csv'):
        rows.append({'stem': p.stem.replace('cleaned_', ''), 'norm': norm(p.stem.replace('cleaned_', ''))})
    stems = pd.DataFrame(rows)
    merged = stems.merge(excel[['model','price','norm']], on='norm', how='left')
    print(merged)

if __name__ == '__main__':
    main()

