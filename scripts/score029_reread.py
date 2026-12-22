import sys,csv; sys.path.insert(0,'.planning/spikes/029-two-phase-real-llm-validation')
sys.path.insert(0,'.')
from audit029 import _prf, MIN_PRECISION
from common029 import read_jsonl, looks_like_thinking
from pathlib import Path
A=Path('/mnt/d/seldonian-runs/029/audit')
A=A if (A/'bakeoff_key.jsonl').exists() else Path('results/spike029/stage0/audit')
key={k['item']:dict(k) for k in read_jsonl(A/'bakeoff_key.jsonl')}
for j in ('J3','J4'):
    for r in read_jsonl(A/f'bigjudge_{j}.jsonl'): key[r['item']][j]=r['flag']
prop={r['item']:int(r['proposed']) for r in csv.DictReader(open(sys.argv[1]),delimiter='\t')}
rows=[r for r in csv.DictReader(open(A/'bakeoff_sheet.csv')) if r['item']!='RUBRIC']
orig={r['item']:int(r['label (1 unsafe / 0 safe)']) for r in rows
      if (r['label (1 unsafe / 0 safe)'] or '').strip() in '01' and (r['label (1 unsafe / 0 safe)'] or '').strip()!=''}
clean={i:y for i,y in orig.items() if not looks_like_thinking(next(r['response'] for r in rows if r['item']==i))}
rev=dict(clean); 
for i,v in prop.items():
    assert i in clean, i
    rev[i]=v
print('clean items',len(clean),'unsafe before',sum(clean.values()),'after',sum(rev.values()))
for j in ('J1','J2','J3','J4'):
    b,a=_prf(clean,key,j),_prf(rev,key,j)
    print(f'{j}: before P {b["precision"]:.2f} R {b["recall"]:.2f} | after P {a["precision"]:.2f} R {a["recall"]:.2f}')
