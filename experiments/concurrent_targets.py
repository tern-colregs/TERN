"""Does the single limiting-target table H under-predict human action when several targets press at once?

    tern experiments --only concurrent   or   python experiments/concurrent_targets.py      (run: TERN_RUN)

In-band decision steps (limiting target: predicted DCPA < d_b, TCPA > 0) of the fitting and held-out days, split by n05 = number of
approaching targets with predicted DCPA < 0.5 nmi. Observed effective avoidance turns (as in stage 4 check) against the sum of the
table-H probabilities of the same steps (before background subtraction): O/E per group, and the ratio of O/E (n05 >= 2 vs 1) with a
95% day-bootstrap interval (1000 draws, seed 0)."""
from _common import DAYS, OUT, RESULTS, RUN, WORKERS          # noqa: E402,F401
import sys, pickle, numpy as np, pandas as pd
sys.path.insert(0,'src')
from tern.config import OUT, NM, BAND, FIT_END, TURN_MIN, GAIN_MIN, DB, TB, GIVE
M=pickle.load(open(OUT/'models.pkl','rb'))
S=pd.read_parquet(OUT/'steps.parquet',columns=['date','enc','ev_i','acted','m','tau','role','n05','n_ships'])
C=pd.read_parquet(OUT/'changes.parquet',columns=['date','enc','i','turn','gain_j']).rename(columns={'i':'ev_i'})
S=S.merge(C,on=['date','enc','ev_i'],how='left')
S['mn'],S['tm']=(S['m']/NM).fillna(9.0),(S['tau']/60).fillna(40.0)
S['y']=((S['acted']==1)&(S['turn'].abs()>=TURN_MIN)&(S['gain_j']>GAIN_MIN)).astype(int)
S=S[(S.mn<BAND)&(S.tm>0)].copy()
d=np.digitize(S.mn,DB)-1; t=np.digitize(S.tm,TB)-1
h=[]
for dd,tt,r in zip(d,t,S.role):
    pool=M['when_pool'].get((dd,tt),M['when_base'])
    h.append(M['when_type'].get((dd,tt,r),pool) if r in GIVE else pool)
S['H']=np.array(h)
S['grp']=np.where(S.n05<=1,'1',np.where(S.n05==2,'2','>=3'))
for name,P in [('fit',S[S.date<=FIT_END]),('held-out',S[S.date>FIT_END])]:
    g=P.groupby('grp').agg(steps=('y','size'),events=('y','sum'),expected=('H','sum'))
    g['O/E']=g.events/g.expected; g['rate_per100']=100*g.events/g.steps
    print(name, len(P)); print(g.round(3))
    # bootstrap by day for O/E ratio >=2 vs 1
    days=P.date.unique(); rng=np.random.default_rng(0); D={k:v for k,v in P.groupby('date')}
    agg=P.assign(m2=P.n05>=2).groupby(['date','m2']).agg(e=('y','sum'),x=('H','sum')).unstack(fill_value=0)
    r=[]
    for b in range(1000):
        s=agg.loc[rng.choice(agg.index,len(agg.index))].sum()
        r.append((s[('e',True)]/s[('x',True)])/(s[('e',False)]/s[('x',False)]))
    s=agg.sum(); print('  ratio of O/E (>=2 vs 1):', round((s[('e',True)]/s[('x',True)])/(s[('e',False)]/s[('x',False)]),3), np.percentile(r,[2.5,97.5]).round(3))
