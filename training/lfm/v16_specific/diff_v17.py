import json,sys,os
sys.path.insert(0,'..')
import torch; torch.cuda.set_per_process_memory_fraction(0.08)
import infer
val=json.load(open('../splits_v2/val.json'))
A=infer.Triage('../lfm2.5-350m-triage-v13-step4250'); B=infer.Triage(sys.argv[1])
def ok(p,L):
    if p['verbal_alertness']!=L['verbal_alertness']: return False
    if L['verbal_alertness']=='NORMAL' and L.get('injury_regions') is not None:
        return [p['injury_regions'],p['injury_types']]==[L['injury_regions'],L['injury_types']]
    return True
for e in val:
    a=A.predict(e['response']); b=B.predict(e['response']); L=e['label']
    if ok(a,L)!=ok(b,L):
        print('LOST' if ok(a,L) else 'GAINED', '|', e['response'][:110])
        print('    gold', L['verbal_alertness'], L.get('injury_regions'), L.get('injury_types'))
        print('    v17 ', b['verbal_alertness'], b['injury_regions'], b['injury_types'])
