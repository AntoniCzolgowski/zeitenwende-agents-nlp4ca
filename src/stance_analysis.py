"""Stance pass (Qwen, 17 positions) against the independent recode, and the compass numbers for every party and run.
Usage: python stance_analysis.py REPO_DIR"""
import json, sys, numpy as np, pandas as pd
REPO=sys.argv[1]; A=f'{REPO}/results/analysis'
packs=json.load(open(f'{REPO}/data/packs.json',encoding='utf-8'))['agents']; G={i:a['group'] for i,a in enumerate(packs)}; N={i:a['name'] for i,a in enumerate(packs)}
SG={}; SN={}
for l in open(f'{REPO}/results/run_speeches.jsonl',encoding='utf-8'):
    r=json.loads(l); SG[(r['cond'],r['run'],r['slot'])]=r['group']; SN[(r['cond'],r['run'],r['slot'])]=r['name']
rows=[]; parsed=0; tot=0; qf=[0,0]
for l in open(f'{REPO}/results/run_stance.jsonl',encoding='utf-8'):
    r=json.loads(l); tot+=1; parsed+=bool(r['parsed'])
    for x in r['stance']:
        qf[1]+=1; qf[0]+=bool(x.get('quote_found'))
    th={x['theme'] for x in r['stance'] if x.get('quote_found')}
    rows.append({'sid':f"{r['cond']}_{r['run']}_{r['slot']}",'cond':r['cond'],'run':r['run'],'slot':r['slot'],'group':SG.get((r['cond'],r['run'],r['slot']),G.get(r['slot'])),'name':SN.get((r['cond'],r['run'],r['slot']),N.get(r['slot'])),'themes':th})
d=pd.DataFrame(rows); d=d[d.slot>0]
print('parsed',parsed,'of',tot,'quotes found',qf)
THEMES=[l.split(' | ')[0] for l in open(f'{REPO}/results_recheck/themes.txt',encoding='utf-8') if l.strip()]
# agreement with the independent recode on the 66 speeches
rc=pd.read_csv(f'{REPO}/results_recheck/recode.tsv',sep='\t'); ids=[x['sid'] for x in json.load(open(f'{REPO}/results_recheck/speeches_sample_ids.json',encoding='utf-8'))]
ref=rc.groupby('sid').theme.apply(set).to_dict(); q=d.set_index('sid').themes.to_dict()
ag=[]
for t in THEMES:
    a=np.array([t in ref.get(s,set()) for s in ids]); b=np.array([t in q.get(s,set()) for s in ids])
    po=(a==b).mean(); pe=a.mean()*b.mean()+(1-a.mean())*(1-b.mean()); k=(po-pe)/(1-pe) if pe<1 else np.nan
    ag.append({'theme':t,'claude_n':int(a.sum()),'qwen_n':int(b.sum()),'agree':round(po,3),'kappa':round(k,2)})
ag=pd.DataFrame(ag); print(ag.to_string()); ag.to_csv(f'{A}/stance_agreement.tsv',sep='\t',index=False)
XP,XN=['100 billion fund','2 percent of GDP','stronger Bundeswehr'],['reject 100 billion fund']
YP,YN=['weapons to Ukraine','more sanctions','SWIFT exclusion','NATO eastern flank'],['stop arms to Ukraine','end sanctions']
def pos(t,P,Ng):
    p=len(t&set(P)); n=len(t&set(Ng)); return (p-n)/(p+n) if p+n else 0.0
d['x']=[pos(t,XP,XN) for t in d.themes]; d['y']=[pos(t,YP,YN) for t in d.themes]
for t in THEMES: d[t]=[t in s for s in d.themes]
d.drop(columns=['themes']).to_csv(f'{A}/stance_speeches.tsv',sep='\t',index=False)
P=['SPD','CDU/CSU','BÜNDNIS 90/DIE GRÜNEN','FDP','AfD','DIE LINKE']
print(d[d.group.isin(P)&d.cond.isin(['REAL','A','P','G1','G2','G3'])].groupby(['group','cond'])[['x','y']].mean().round(2).unstack(1).to_string())
afd=d[d.group=='AfD']; show=['stop arms to Ukraine','reject 100 billion fund','100 billion fund','stronger Bundeswehr','end sanctions','talks, diplomacy','nuclear power']
print(afd.groupby('cond')[show].mean().round(2).assign(n=afd.groupby('cond').size()).to_string())
print(afd[afd.cond.isin(['REAL','A'])].groupby(['cond','name'])[['x','y']+show[:4]].mean().round(2).to_string())
# spread inside a party on the compass: mean distance of its speeches to the party mean, per debate
def spread(g):
    return float(np.sqrt(((g[['x','y']]-g[['x','y']].mean())**2).sum(axis=1)).mean())
sprd=d[d.group.isin(P)].groupby(['cond','run','group']).apply(spread).groupby(['group','cond']).mean().round(2).unstack(1)
print(sprd[['REAL','A','P','G1','G2','G3']].to_string())
cen=d[d.group.isin(P[:4])]; print(cen.groupby('cond')[['100 billion fund','weapons to Ukraine','refugees, humanitarian aid','stronger Bundeswehr','more sanctions','end Russian energy dependence']].mean().round(2).loc[['REAL','A','P','F']].to_string())
