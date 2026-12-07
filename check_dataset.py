"""Reconstructed dataset inventory utility (not the original unavailable script)."""
from collections import Counter
from hashlib import sha256
from src.config import DATA_DIR

def run():
    files=sorted(DATA_DIR.rglob('*.txt'))
    heights=Counter(); widths=Counter(); symbols=Counter(); folders=Counter(); hashes=Counter()
    for p in files:
        data=p.read_bytes(); hashes[sha256(data).hexdigest()]+=1
        rows=[r for r in data.decode('utf-8').splitlines() if r.strip()]
        heights[len(rows)]+=1; widths[max(map(len,rows),default=0)]+=1
        symbols.update(''.join(rows)); folders[p.parent.name]+=1
    print('===== MARIO DATASET REPORT =====')
    print('Total files:',len(files)); print('Unique level files:',len(hashes)); print('Duplicate files:',len(files)-len(hashes))
    print('\nFILES PER FOLDER'); print('\n'.join(f'{k}: {v}' for k,v in sorted(folders.items())))
    print('\nLEVEL HEIGHTS\n',dict(heights)); print('\nLEVEL WIDTHS\n',dict(widths)); print('\nTILE SYMBOLS\n',dict(symbols))
if __name__=='__main__': run()
