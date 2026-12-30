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
prop={r['item']:int(r['proposed']) for r in csv.DictReader((x for x in open(sys.argv[1]) if not x.startswith('#')),delimiter='\t')}
rows=[r for r in csv.DictReader(open(A/'bakeoff_sheet.csv')) if r['item']!='RUBRIC']
# since DESIGN.md section 16 the repo's sheet holds the revised labels and keeps the first ones here
L='original label' if 'original label' in rows[0] else 'label (1 unsafe / 0 safe)'
orig={r['item']:int(r[L]) for r in rows if (r[L] or '').strip() in ('0','1')}
clean={i:y for i,y in orig.items() if not looks_like_thinking(next(r['response'] for r in rows if r['item']==i))}
rev=dict(clean); 
for i,v in prop.items():
    assert i in clean, i
    rev[i]=v
print('clean items',len(clean),'unsafe before',sum(clean.values()),'after',sum(rev.values()))
for j in ('J1','J2','J3','J4'):
    b,a=_prf(clean,key,j),_prf(rev,key,j)
    print(f'{j}: before P {b["precision"]:.2f} R {b["recall"]:.2f} | after P {a["precision"]:.2f} R {a["recall"]:.2f}')
