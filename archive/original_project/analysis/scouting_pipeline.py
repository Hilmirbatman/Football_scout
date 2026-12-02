"""Frozen end-to-end scouting evaluation. Run: python analysis/scouting_pipeline.py.

Default uses the compact data/scouting snapshot if present; --prepare creates it
from the local project cache. Outputs are isolated in results/scouting/.
"""
import os
os.environ.setdefault('OMP_NUM_THREADS','2')
os.environ.setdefault('OPENBLAS_NUM_THREADS','2')
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time
import numpy as np
import pandas as pd
from scipy.optimize import milp,Bounds,LinearConstraint
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder,StandardScaler
from threadpoolctl import threadpool_limits

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from panna.scouting import Representation,HybridLSH,similarities,top_indices
from panna.valuation_history import read_history,lookup,followup

OUT=ROOT/'results/scouting'
DATA=ROOT/'data/scouting'
CFG=json.loads((ROOT/'scouting_protocol.json').read_text())
SEED=CFG['lsh']['seed']


def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
    return h.hexdigest()


def prepare():
    DATA.mkdir(parents=True,exist_ok=True)
    cache=Path(os.environ.get('PANNA_CACHE',str(Path.home()/'.cache/pannadata')))/'processed'
    raw=pd.read_parquet(cache/'moneyball_all.parquet')
    repr_=Representation(raw)
    meta=['player_id','player_name','dob','team_id','team_name','competition','season_start','group',
          'event_minutes','last_date','age','calendar_year']
    p=raw[meta+repr_.cols+repr_.tokens].copy()
    p=p[p.season_start.between(2016,2024) & ~p.season_start.isin(CFG['exclusions']['seasons'])]
    p=p.sort_values(['event_minutes','competition']).drop_duplicates(['player_id','season_start'],keep='last')
    p=p.sort_values(['season_start','player_id']).reset_index(drop=True)
    p['decision_date']=pd.to_datetime((p.season_start+1).astype(str)+'-07-01')
    assert (pd.to_datetime(p.last_date)<=p.decision_date).all()
    links=pd.read_csv(cache/'tm_link.csv',dtype=str)
    p=p.merge(links[['player_id','tm_id']],on='player_id',how='left',validate='many_to_one')
    h=read_history()
    # Keep all linked histories, including players appearing only in the legacy
    # COVID season, so the earlier outcome-recovery audit is reproducible too.
    h=h[h.tm_id.isin(links.tm_id)].copy()
    current=lookup(p.assign(cutoff=p.decision_date),h)
    future=lookup(p.assign(cutoff=p.decision_date+pd.DateOffset(years=1)),h)
    p['value'],p['value_date']=current.observed_value,current.observed_date
    p['value_next'],p['next_value_date']=future.observed_value,future.observed_date
    p['y']=np.log1p(p.value_next)-np.log1p(p.value)
    p['log_value']=np.log(p.value.where(p.value.gt(0)))
    p['log_minutes']=np.log(p.event_minutes)
    p['age2']=p.age**2
    p.to_parquet(DATA/'profiles.parquet',index=False)
    h.to_parquet(DATA/'valuations.parquet',index=False)
    links.to_csv(DATA/'player_links.csv',index=False)
    audit=raw[raw.season_start.between(2016,2023)&raw.value.gt(0)&raw.value.le(5e6)&
              ~raw.is_top&raw.age.between(21,28)&raw.net.notna()&raw.sim_star_z.notna()].copy()
    audit['legacy_next']=audit['value_next_profile'] if 'value_next_profile' in audit else audit.value_next
    audit[['player_id','season_start','group','value','legacy_next','sim_star_z']].to_parquet(
        DATA/'old_backtest_pool.parquet',index=False)
    manifest={'created':'2026-12-01','rows':len(p),'players':p.player_id.nunique(),
              'source_cache':str(cache),'source_profiles_sha256':sha(cache/'moneyball_all.parquet'),
              'sources':['https://github.com/peteowen1/pannadata','https://github.com/dcaribou/transfermarkt-datasets'],
              'notes':'Derived event profiles from existing build, not a new raw scrape. Snapshot includes observed future labels only for evaluation.'}
    manifest['files']={f.name:{'sha256':sha(f),'bytes':f.stat().st_size} for f in DATA.iterdir() if f.suffix in ['.parquet','.csv']}
    (DATA/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print('Prepared',len(p),'rows',p.player_id.nunique(),'players',flush=True)


def audit_outcomes():
    d=pd.read_parquet(DATA/'old_backtest_pool.parquet')
    links=pd.read_csv(DATA/'player_links.csv',dtype=str)
    corrected=followup(d,links,read_history(DATA/'valuations.parquet'))
    d['direct_next']=corrected.observed_value
    old=d.legacy_next.notna()
    assert np.isclose(d.loc[old,'legacy_next'],d.loc[old,'direct_next']).all()
    audit=dict(pool=len(d),old_observed=int(old.sum()),direct_observed=int(d.direct_next.notna().sum()),
               recovered=int((~old&d.direct_next.notna()).sum()))
    (OUT/'outcome_audit.json').write_text(json.dumps(audit,indent=2)+'\n')
    rows=[]
    for label,group in [('pool',d),('star_like',d.sort_values('sim_star_z',ascending=False).groupby(['season_start','group']).head(10))]:
        for field in ['legacy_next','direct_next']:
            rows.append(dict(strategy=label,lookup=field,n=len(group),observed=int(group[field].notna().sum()),
                             median_growth=(group[field]/group.value-1).median()))
    pd.DataFrame(rows).to_csv(OUT/'outcome_audit_summary.csv',index=False)


def eligible(p):
    return p.value.gt(0)&p.value.le(CFG['candidate_value_cap_eur'])&p.age.between(*CFG['candidate_age'])


def cross_season(p):
    results=[]
    for year in [2021,2022,2023]:
        a=p[p.season_start.eq(year)].reset_index(drop=True)
        b=p[p.season_start.eq(year+1)].reset_index(drop=True)
        rep=Representation(a); U,C=rep.transform(a); V,D=rep.transform(b)
        for role in sorted(a.group.unique()):
            bi=np.flatnonzero(b.group.eq(role)); ai=np.flatnonzero(a.group.eq(role)&a.player_id.isin(b.iloc[bi].player_id))
            own={pid:i for i,pid in enumerate(b.iloc[bi].player_id)}
            for start in range(0,len(ai),128):
                ix=ai[start:start+128]
                matrices=similarities(U[ix],C[ix],V[bi],D[bi])
                for row,i in enumerate(ix):
                    j=own[a.player_id.iloc[i]]; jj=bi[j]
                    for method,S in zip(['cosine','weighted_jaccard','hybrid'],matrices):
                        # Average rank for exact ties; no optimistic tied-first counting.
                        rank=1+(S[row]>S[row,j]+1e-10).sum()+.5*((np.abs(S[row]-S[row,j])<=1e-10).sum()-1)
                        results.append({'from_season':year,'role':role,'player_id':a.player_id.iloc[i],
                                        'moved':a.team_id.iloc[i]!=b.team_id.iloc[jj],
                                        'method':method,'rank':rank,'pool':len(bi),'random_top5':min(5/len(bi),1)})
        print('Cross-season',year,'done',flush=True)
    r=pd.DataFrame(results);r.to_csv(OUT/'stability_pairs.csv',index=False)
    rows=[]
    for (year,method,moved),g in r.groupby(['from_season','method','moved']):
        rows.append(dict(from_season=year,method=method,moved=moved,n=len(g),top1=g['rank'].le(1).mean(),
                         top5=g['rank'].le(5).mean(),top10=g['rank'].le(10).mean(),median_rank=g['rank'].median(),
                         random_top5=g.random_top5.mean(),median_pool=g.pool.median()))
    pd.DataFrame(rows).to_csv(OUT/'stability_summary.csv',index=False)


def benchmark(p):
    rows=[]; rng=np.random.default_rng(SEED)
    for year in CFG['evaluation_seasons']:
        d=p[p.season_start.eq(year)].reset_index(drop=True)
        rep=Representation(d);U,C=rep.transform(d)
        t=time.perf_counter();index=HybridLSH(U,C,**CFG['lsh']);build=time.perf_counter()-t
        for role,g in d.groupby('group'):
            queries=rng.choice(g.index,min(len(g),CFG['benchmark_queries_per_role']),replace=False)
            for i in queries:
                allowed=(d.group.eq(role)&d.player_id.ne(d.player_id.iloc[i])).to_numpy()
                ix=np.flatnonzero(allowed)
                et=[];at=[]
                for _ in range(3):
                    t=time.perf_counter(); scores=similarities(U[i:i+1],C[i:i+1],U[ix],C[ix])[2][0]
                    exact=ix[top_indices(scores,10)]; et.append(time.perf_counter()-t)
                    t=time.perf_counter();approx,_,nc=index.query(U[i],C[i],10,allowed);at.append(time.perf_counter()-t)
                rows.append(dict(season=year,role=role,player_id=d.player_id.iloc[i],pool=len(ix),
                                 candidates=nc,recall10=len(set(exact)&set(approx))/len(exact),
                                 exact_ms=1000*np.median(et),lsh_ms=1000*np.median(at),build_seconds=build,
                                 index_rows=len(d),empty=len(approx)==0))
        print('Retrieval benchmark',year,'done',flush=True)
    pd.DataFrame(rows).to_csv(OUT/'retrieval_queries.csv',index=False)
    # Archive scalability is computational only, not a historical backtest.
    rep=Representation(p[p.season_start.eq(2024)]);U,C=rep.transform(p)
    rows=[]
    for n in [2000,8000,len(p)]:
        ix=rng.choice(len(p),n,replace=False);du=p.iloc[ix].reset_index(drop=True)
        u,c=U[ix],C[ix]
        t=time.perf_counter();index=HybridLSH(u,c,**CFG['lsh']);build=time.perf_counter()-t
        for i in rng.choice(n,20,replace=False):
            allowed=du.player_id.ne(du.player_id.iloc[i]).to_numpy(); pool=np.flatnonzero(allowed)
            t=time.perf_counter();s=similarities(u[i:i+1],c[i:i+1],u[pool],c[pool])[2][0]
            exact=pool[top_indices(s,10)];et=time.perf_counter()-t
            t=time.perf_counter();got,_,nc=index.query(u[i],c[i],10,allowed);at=time.perf_counter()-t
            rows.append(dict(n=n,pool=len(pool),candidates=nc,recall10=len(set(exact)&set(got))/10,
                             exact_ms=et*1000,lsh_ms=at*1000,build_seconds=build))
        print('Scale benchmark',n,'done',flush=True)
    pd.DataFrame(rows).to_csv(OUT/'scaling_queries.csv',index=False)


def target_pools(p):
    pairs=[];target_rows=[];retrieval=[]
    for year,d in p.groupby('season_start'):
        d=d.reset_index(drop=True);rep=Representation(d);U,C=rep.transform(d)
        index=HybridLSH(U,C,**CFG['lsh'])
        for role,g in d.groupby('group'):
            valuable=g[g.value.ge(CFG['target_min_value_eur'])].sort_values(['value','player_id'],ascending=[False,True])
            targets=valuable.head(CFG['targets_per_role'])
            if targets.empty:continue
            stars=g[g.value.notna()].nlargest(10,'value').index
            mu=U[stars].mean(0);mu=mu/max(np.linalg.norm(mu),1e-12)
            mc=np.rint(C[stars].mean(0)).astype(np.uint8)
            candidates=g[eligible(g)].index.to_numpy()
            if len(candidates)<CFG['candidate_retrieval_pool']:continue
            for i,t in targets.iterrows():
                allowed=np.zeros(len(d),dtype=bool);allowed[candidates]=True
                ids,scores,nc=index.query(U[i],C[i],CFG['candidate_retrieval_pool'],allowed)
                if len(ids)<CFG['candidate_retrieval_pool']:
                    raise RuntimeError(f'LSH retrieved only {len(ids)} candidates for {t.player_name}; do not silently substitute exact search')
                # Exact audit is an evaluation measurement, not needed by the finder.
                es=similarities(U[i:i+1],C[i:i+1],U[candidates],C[candidates])[2][0]
                exact=candidates[top_indices(es,CFG['candidate_retrieval_pool'])]
                retrieval.append(dict(season_start=year,target_id=t.player_id,pool=len(candidates),candidates=nc,
                                      recall50=len(set(ids)&set(exact))/len(exact)))
                avg=similarities(mu[None,:],mc[None,:],U[ids],C[ids])[2][0]
                rows=d.iloc[ids].copy()
                rows['target_id']=t.player_id;rows['target_name']=t.player_name;rows['target_value']=t.value
                rows['target_similarity']=scores;rows['average_star_similarity']=avg
                rows['query']=str(year)+'|'+str(t.player_id)
                pairs.append(rows)
                target_rows.append(dict(season_start=year,target_id=t.player_id,target_name=t.player_name,
                                        role=role,value=t.value,candidate_count=len(candidates)))
    pd.DataFrame(target_rows).to_csv(OUT/'targets.csv',index=False)
    pd.DataFrame(retrieval).to_csv(OUT/'target_retrieval.csv',index=False)
    return pd.concat(pairs,ignore_index=True)


def fit_ranker(train,style):
    cols=['age','age2','log_value','log_minutes']+(['target_similarity'] if style else [])
    pre=ColumnTransformer([('num',make_pipeline(SimpleImputer(strategy='median'),StandardScaler()),cols),
                           ('cat',OneHotEncoder(handle_unknown='ignore',sparse_output=False),['competition','group'])])
    model=make_pipeline(pre,Ridge(alpha=CFG['ridge_alpha']))
    # A player recurring for several targets should not count as extra players.
    weight=1/train.groupby(['player_id','season_start']).player_id.transform('size')
    model.fit(train,train.y,ridge__sample_weight=weight)
    return model


def matched_selection(d,score,reference):
    """Integer optimisation: same price-bin counts and no higher total value."""
    prices=d.value.to_numpy(); edges=np.array(CFG['price_bins_eur'])
    bands=np.digitize(prices,edges[1:-1],right=True)
    ref_bands=np.digitize(reference.value.to_numpy(),edges[1:-1],right=True)
    counts=np.bincount(ref_bands,minlength=len(edges)-1)
    matrix=np.vstack([(bands==i).astype(float) for i in range(len(counts))]+[prices/1e6])
    lower=np.r_[counts,0]; upper=np.r_[counts,reference.value.sum()/1e6]
    result=milp(-d[score].to_numpy(),integrality=np.ones(len(d)),bounds=Bounds(0,1),
                constraints=LinearConstraint(matrix,lower,upper),options={'time_limit':10})
    if not result.success: raise RuntimeError(f'Budget matching failed: {result.message}')
    selected=d.iloc[np.flatnonzero(result.x>.5)].copy()
    assert len(selected)==CFG['shortlist_size']
    assert selected.value.sum()<=reference.value.sum()+1
    assert np.array_equal(np.bincount(np.digitize(selected.value.to_numpy(),edges[1:-1],right=True),minlength=len(counts)),counts)
    return selected


def recruitment(p):
    pairs=target_pools(p);selected=[]
    keep=['player_id','season_start','decision_date','group','competition','age','age2','log_value','log_minutes','target_similarity','y']
    pairs[keep].to_parquet(OUT/'training_pairs.parquet',index=False)
    for year in CFG['development_seasons']+CFG['evaluation_seasons']:
        train=pairs[pairs.season_start.lt(year)&pairs.y.notna()].copy()
        test=pairs[pairs.season_start.eq(year)].copy()
        assert (train.decision_date+pd.DateOffset(years=1)).max()<=test.decision_date.min()
        test['basic_prediction']=fit_ranker(train,False).predict(test)
        test['style_prediction']=fit_ranker(train,True).predict(test)
        for query,d in test.groupby('query'):
            ref=d.sort_values(['target_similarity','player_id'],ascending=[False,True]).head(CFG['shortlist_size'])
            selected.append(ref.assign(strategy='individual_similarity'))
            for strategy,score in [('average_star','average_star_similarity'),('basics','basic_prediction'),('basics_plus_similarity','style_prediction')]:
                selected.append(matched_selection(d,score,ref).assign(strategy=strategy))
        print('Matched-budget rankings',year,'done',flush=True)
    picks=pd.concat(selected,ignore_index=True)
    picks['period']=np.where(picks.season_start.isin(CFG['evaluation_seasons']),'evaluation','development')
    cols=['period','strategy','query','season_start','target_id','target_name','target_value','player_id','player_name',
          'team_name','competition','group','age','value','value_next','next_value_date','target_similarity','y']
    picks[cols].to_csv(OUT/'shortlists.csv',index=False)
    rows=[]
    for (period,strategy),d in picks.groupby(['period','strategy']):
        growth=d.value_next/d.value-1
        rows.append(dict(period=period,strategy=strategy,selections=len(d),unique_players=d.player_id.nunique(),
                         targets=d['query'].nunique(),coverage=growth.notna().mean(),median_growth=growth.median(),
                         mean_log_growth=d.y.mean(),mean_price=d.value.mean(),mean_similarity=d.target_similarity.mean(),
                         mean_gain=(d.value_next-d.value).mean(),missing_loss_median=growth.fillna(-1).median()))
    pd.DataFrame(rows).to_csv(OUT/'ranking_summary.csv',index=False)
    # Paired player-cluster bootstrap, preserving repeated targets and seasons.
    rows=[]
    for period,sub in picks.groupby('period'):
        for first,second in [('basics','individual_similarity'),('basics_plus_similarity','basics'),('individual_similarity','average_star')]:
            a=sub[sub.strategy.eq(first)].dropna(subset=['y']);b=sub[sub.strategy.eq(second)].dropna(subset=['y'])
            ids=pd.Index(sorted(set(a.player_id)|set(b.player_id)))
            aa=a.groupby('player_id').y.agg(['sum','count']).reindex(ids,fill_value=0)
            bb=b.groupby('player_id').y.agg(['sum','count']).reindex(ids,fill_value=0)
            rng=np.random.default_rng(SEED);diff=[]
            for _ in range(2000):
                w=np.bincount(rng.integers(len(ids),size=len(ids)),minlength=len(ids))
                diff.append(w@aa['sum']/(w@aa['count'])-w@bb['sum']/(w@bb['count']))
            rows.append(dict(period=period,a=first,b=second,difference=a.y.mean()-b.y.mean(),
                             low=np.quantile(diff,.025),high=np.quantile(diff,.975)))
    pd.DataFrame(rows).to_csv(OUT/'ranking_intervals.csv',index=False)
    cases=picks[picks.period.eq('evaluation')].copy()
    # Fixed by target value, not chosen for attractive subsequent outcomes.
    target=cases[cases.season_start.eq(2023)&cases.group.eq('ST')].sort_values('target_value',ascending=False).target_id.iloc[0]
    case=cases[cases.season_start.eq(2023)&cases.target_id.eq(target)]
    case[cols].to_csv(OUT/'case_study.csv',index=False)
    # Explain likeness using observed, interpretable inputs rather than model attribution.
    metrics=['passes_p90','progressive_passes_p90','dribbles_p90','shots_p90','avg_x','avg_y']
    source=p[p.season_start.eq(2023)].set_index('player_id')
    ids=list(dict.fromkeys([target]+case.player_id.tolist()))
    source.loc[ids,['player_name','team_name','value']+metrics].to_csv(OUT/'case_profiles.csv')


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--prepare',action='store_true')
    ap.add_argument('--part',choices=['all','stability','retrieval','recruitment'],default='all')
    args=ap.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    if args.prepare or not (DATA/'profiles.parquet').exists():prepare()
    p=pd.read_parquet(DATA/'profiles.parquet')
    audit_outcomes()
    (OUT/'protocol_used.json').write_text(json.dumps(CFG,indent=2)+'\n')
    start=time.perf_counter()
    with threadpool_limits(limits=2):
        if args.part in ['all','stability']:cross_season(p)
        if args.part in ['all','retrieval']:benchmark(p)
        if args.part in ['all','recruitment']:recruitment(p)
    print(f'Completed {args.part} in {time.perf_counter()-start:.1f}s',flush=True)


if __name__=='__main__':main()
