"""Club-specific CM recruitment: role fit, sporting forecasts and valuation gaps.

Historical outcomes occur at actual clubs. This is a retrospective shortlist test,
not an estimate of the effect of signing a player for a hypothetical destination.
"""
import json
from pathlib import Path
import sys
import argparse
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from threadpoolctl import threadpool_limits
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from panna.scouting import Representation,HybridLSH,similarities,top_indices
from panna.cluster_search import kmeans,davies_bouldin
from analysis.scouting_pipeline import matched_selection,CFG as ORIGINAL

CFG=json.loads((ROOT/'club_recruitment_protocol.json').read_text())
OUT=ROOT/'results/club_recruitment'
FEATURES=['age','age2','log_minutes','role_activity','progressive_passes_p90',
          'progressive_carries_p90','recoveries_p90','interceptions_p90',
          'pass_accuracy','tackles_won_share','dispossessed_p90','key_passes_p90']


def style_representation(d):
    # Percentile columns are role-score components, not additional per-90 style
    # features. Exclude them so the four chosen actions are not counted twice.
    return Representation(d.drop(columns=[c for c in d if c.startswith('pct_')]))


def activity_scores(p):
    """Score all positions against same-league/season CM reference distributions.

    Midrank empirical percentiles stay in [0,1] and permit evaluation after a
    position change. A missing metric produces an unknown composite, not a zero.
    """
    p=p.copy()
    for metric in CFG['role_metrics']:p['pct_'+metric]=np.nan
    for _,g in p.groupby(['competition','season_start']):
        ref=g[g.group.eq(CFG['role'])]
        if len(ref)<20:continue
        for metric in CFG['role_metrics']:
            a=np.sort(ref[metric].dropna().to_numpy())
            if len(a)<20:continue
            x=g[metric].to_numpy()
            pct=(np.searchsorted(a,x,'left')+np.searchsorted(a,x,'right'))/(2*len(a))
            pct[~np.isfinite(x)]=np.nan
            p.loc[g.index,'pct_'+metric]=pct
    p['role_activity']=p[['pct_'+m for m in CFG['role_metrics']]].mean(axis=1,skipna=False)
    return p


def load_profiles():
    p=activity_scores(pd.read_parquet(ROOT/'data/scouting/profiles.parquet'))
    assert not p.duplicated(['player_id','season_start']).any()
    assert (pd.to_datetime(p.last_date)<=p.decision_date).all()
    nxt=p[['player_id','season_start','group','team_id','team_name','role_activity',
           'event_minutes','decision_date']].copy()
    nxt['season_start']-=1
    nxt=nxt.rename(columns={c:'next_'+c for c in nxt if c not in ['player_id','season_start']})
    return p.merge(nxt,on=['player_id','season_start'],how='left',validate='one_to_one')


def eligible_clubs(p,year,lower_half=True):
    d=p[p.season_start.eq(year)]
    rows=[]
    for (league,tid),g in d.groupby(['competition','team_id']):
        known=g.value.gt(0); cms=g[g.group.eq(CFG['role'])]
        if len(g)<CFG['club_min_profiles'] or known.mean()<CFG['club_min_value_coverage'] or len(cms)<CFG['club_min_cm_profiles']:continue
        rows.append(dict(season=year,competition=league,team_id=tid,team_name=g.team_name.iloc[0],
                         profiles=len(g),cm_profiles=len(cms),value_coverage=known.mean(),
                         median_value=g.loc[known,'value'].median(),observed_squad_value=g.loc[known,'value'].sum()))
    clubs=pd.DataFrame(rows)
    if clubs.empty:return clubs
    if not lower_half:return clubs
    selected=[]
    for _,g in clubs.groupby('competition'):
        if len(g)>=4:selected.append(g.sort_values(['median_value','team_id']).head(len(g)//2))
    return pd.concat(selected,ignore_index=True) if selected else clubs.iloc[:0]


def fit_model(train,target):
    # Current market price is deliberately excluded from the price-estimation model.
    cols=FEATURES+(['log_value'] if target=='next_role_activity' else [])
    pre=ColumnTransformer([
        ('num',make_pipeline(SimpleImputer(strategy='median'),StandardScaler()),cols),
        ('cat',OneHotEncoder(handle_unknown='ignore',sparse_output=False),['competition'])])
    model=make_pipeline(pre,Ridge(alpha=CFG['ridge_alpha']))
    model.fit(train,train[target])
    return model


def training_rows(p,year,target):
    d=p[p.group.eq(CFG['role']) & p.season_start.lt(year) & p[target].notna()].copy()
    cutoff=pd.Timestamp(year+1,7,1)
    if target=='next_role_activity':
        d=d[d.next_decision_date.le(cutoff)]
        assert d.next_decision_date.max()<=cutoff
    return d


def forecast(p,year):
    d=p[p.season_start.eq(year)&p.group.eq(CFG['role'])].copy()
    metrics=[];model_info=[]
    for target,label in [('next_role_activity','predicted_activity'),('log_value','predicted_log_value')]:
        train=training_rows(p,year,target)
        model=fit_model(train,target)
        prediction=model.predict(d)
        if target=='next_role_activity':prediction=prediction.clip(0,1)
        d[label]=prediction
        # A previous cohort supplies an honest past-only residual scale, not a
        # guaranteed individual confidence interval under temporal/domain shift.
        cal_year=int(train.season_start.max())
        earlier=training_rows(p,cal_year,target)
        calibration=train[train.season_start.eq(cal_year)]
        cal_model=fit_model(earlier,target)
        cp=cal_model.predict(calibration)
        if target=='next_role_activity':cp=cp.clip(0,1)
        width=float(np.quantile(np.abs(cp-calibration[target]),.90))
        d[label+'_low']=prediction-width;d[label+'_high']=prediction+width
        if target=='next_role_activity':
            d[label+'_low']=d[label+'_low'].clip(0,1);d[label+'_high']=d[label+'_high'].clip(0,1)
        model_info.append(dict(season=year,target=target,training_rows=len(train),
                               latest_training_season=int(train.season_start.max()),calibration_season=cal_year,
                               calibration_rows=len(calibration),absolute_error_q90=width,
                               latest_label_date=str(train.next_decision_date.max()) if target=='next_role_activity' else str(train.decision_date.max())))
        # Evaluate only affordable candidates, rather than padding accuracy with expensive stars.
        valid=d[d.age.between(*CFG['age_range'])&d.value.gt(0)&d.value.le(CFG['value_cap_eur'])&d.role_activity.notna()]
        obs=valid[valid[target].notna()]
        if not len(obs):continue
        constant=float(train[target].mean())
        baselines={'ridge':obs[label], 'past_mean':np.repeat(constant,len(obs))}
        if target=='next_role_activity':baselines['previous_activity']=obs.role_activity
        for name,est in baselines.items():
            e=np.asarray(est)-obs[target].to_numpy()
            metrics.append(dict(season=year,target=target,model=name,n=len(obs),eligible=len(valid),
                                coverage=len(obs)/len(valid),mae=np.abs(e).mean(),rmse=np.sqrt((e**2).mean())))
    d['estimated_value']=np.exp(d.predicted_log_value)
    d['estimated_value_low']=np.exp(d.predicted_log_value_low)
    d['estimated_value_high']=np.exp(d.predicted_log_value_high)
    d['valuation_gap']=d.predicted_log_value-d.log_value
    return d,metrics,model_info


def select_k(p):
    d=p[p.season_start.eq(CFG['development_season'])&p.group.eq(CFG['role'])]
    U,_=style_representation(d).transform(d)
    rows=[]
    for k in CFG['cluster_k_grid']:
        labels,centres,inertia,it=kmeans(U,k=k,n_init=CFG['cluster_n_init'],max_iter=CFG['cluster_max_iter'],seed=CFG['seed'])
        rows.append(dict(k=k,davies_bouldin=davies_bouldin(U,labels),inertia=inertia,iterations=it))
    q=pd.DataFrame(rows);choice=int(q.sort_values(['davies_bouldin','k']).iloc[0].k)
    q.to_csv(OUT/'cluster_development.csv',index=False)
    (OUT/'cluster_choice.json').write_text(json.dumps({'k':choice,'selected_using_season':CFG['development_season']},indent=2)+'\n')
    return choice


def year_context(p,year,k):
    d,metrics,info=forecast(p,year);d=d.reset_index(drop=True)
    U,C=style_representation(d).transform(d)
    labels,centres,inertia,it=kmeans(U,k=k,n_init=CFG['cluster_n_init'],max_iter=CFG['cluster_max_iter'],seed=CFG['seed'])
    d['style_cluster']=labels
    lsh=HybridLSH(U,C,**ORIGINAL['lsh'])
    return d,U,C,lsh,metrics,info,dict(season=year,k=k,davies_bouldin=davies_bouldin(U,labels),inertia=inertia,iterations=it)


def club_candidates(context,team_id,cap=None):
    d,U,C,lsh,*_=context
    own=np.flatnonzero(d.team_id.eq(team_id))
    if len(own)<CFG['club_min_cm_profiles']:raise ValueError('Club requires at least two reliable CM profiles')
    weights=d.event_minutes.iloc[own].to_numpy()
    u=np.average(U[own],axis=0,weights=weights);u/=max(np.linalg.norm(u),1e-12)
    c=np.rint(np.average(C[own],axis=0,weights=weights)).astype(np.uint8)
    clusters=set(d.style_cluster.iloc[own])
    allowed=(d.team_id.ne(team_id)&d.value.gt(0)&d.value.le(cap or CFG['value_cap_eur'])&
             d.age.between(*CFG['age_range'])&d.style_cluster.isin(clusters)&d.role_activity.notna()).to_numpy()
    ids,sim,n=lsh.query(u,c,CFG['retrieval_pool'],allowed)
    rows=d.iloc[ids].copy();rows['fit']=sim
    # Exact scores are an evaluation audit only; retrieval itself uses the hash buckets.
    ix=np.flatnonzero(allowed)
    exact=ix[top_indices(similarities(u[None,:],c[None,:],U[ix],C[ix])[2][0],CFG['retrieval_pool'])] if len(ix) else ix
    audit=dict(eligible=len(ix),examined=n,returned=len(ids),recall50=len(set(exact)&set(ids))/len(exact) if len(exact) else np.nan,
               incumbent_clusters='|'.join(map(str,sorted(clusters))))
    return rows,audit


def pareto_flags(d):
    # A player is dominated when another costs no more, fits no worse, and has
    # at least as high predicted activity, with one strict improvement.
    a=np.c_[-d.value.to_numpy(),d.fit.to_numpy(),d.predicted_activity.to_numpy()]
    return np.array([not np.any(np.all(a>=x,axis=1)&np.any(a>x,axis=1)) for x in a])


def summarise(picks):
    rows=[]
    for (period,strategy),g in picks.groupby(['period','strategy']):
        known=g.next_role_activity.notna(); y=g.next_role_activity
        stable=g[g.next_group.eq(CFG['role'])]
        rows.append(dict(period=period,strategy=strategy,selections=len(g),clubs=g['query'].nunique(),
                         unique_players=g.player_id.nunique(),coverage=known.mean(),
                         observed_activity=y.mean(),activity_lower_bound=y.fillna(0).mean(),
                         activity_upper_bound=y.fillna(1).mean(),stable_cm_observed=stable.next_role_activity.notna().sum(),
                         stable_cm_activity=stable.next_role_activity.mean(),
                         observed_next_minutes=g.next_event_minutes.mean(),mean_price=g.value.mean(),mean_fit=g.fit.mean(),
                         mean_previous_activity=g.role_activity.mean(),mean_predicted_activity=g.predicted_activity.mean(),
                         valuation_coverage=g.value_next.notna().mean(),median_value_growth=(g.value_next/g.value-1).median()))
    pd.DataFrame(rows).to_csv(OUT/'ranking_summary.csv',index=False)
    ci=[]
    for period,g in picks.groupby('period'):
        reference=g[g.strategy.eq('previous_activity')]
        for strategy in CFG['ranking_strategies'][1:]:
            a=g[g.strategy.eq(strategy)].dropna(subset=['next_role_activity'])
            b=reference.dropna(subset=['next_role_activity'])
            ids=pd.Index(sorted(set(a.player_id)|set(b.player_id)))
            aa=a.groupby('player_id').next_role_activity.agg(['sum','count']).reindex(ids,fill_value=0)
            bb=b.groupby('player_id').next_role_activity.agg(['sum','count']).reindex(ids,fill_value=0)
            rng=np.random.default_rng(CFG['seed']);diff=[]
            for _ in range(CFG['bootstrap_replicates']):
                w=np.bincount(rng.integers(len(ids),size=len(ids)),minlength=len(ids))
                if w@aa['count'] and w@bb['count']:diff.append(w@aa['sum']/(w@aa['count'])-w@bb['sum']/(w@bb['count']))
            ci.append(dict(period=period,strategy=strategy,reference='previous_activity',
                           difference=a.next_role_activity.mean()-b.next_role_activity.mean(),
                           low=np.quantile(diff,.025),high=np.quantile(diff,.975),replicates=len(diff)))
    pd.DataFrame(ci).to_csv(OUT/'ranking_intervals.csv',index=False)


def run():
    OUT.mkdir(parents=True,exist_ok=True)
    (OUT/'protocol_used.json').write_text(json.dumps(CFG,indent=2)+'\n')
    p=load_profiles();k=select_k(p)
    picks=[];retrieval=[];metrics=[];infos=[];quality=[];clusters=[];allclubs=[];predictions=[]
    for year in [CFG['development_season']]+CFG['evaluation_seasons']+[CFG['unscored_recommendation_season']]:
        context=year_context(p,year,k);d=context[0]
        metrics+=context[4];infos+=context[5];quality.append(context[6])
        for cluster,g in d.groupby('style_cluster'):
            row=dict(season=year,cluster=cluster,players=len(g))
            row.update({m:g[m].median() for m in CFG['role_metrics']+['passes_p90','pass_accuracy','avg_x']})
            clusters.append(row)
        predcols=['player_id','player_name','team_name','season_start','competition','age','value','style_cluster',
                  'role_activity','next_role_activity','next_group','next_event_minutes','predicted_activity',
                  'predicted_activity_low','predicted_activity_high','estimated_value','estimated_value_low','estimated_value_high','valuation_gap']
        predictions.append(d[predcols])
        clubs=eligible_clubs(p,year);allclubs.append(clubs)
        # Fix the demonstration from pre-decision club fields before retrieving any candidates.
        case=None
        process=clubs.copy()
        if year==CFG['case_season']:
            available=eligible_clubs(p,year,lower_half=False)
            case=available[available.competition.eq(CFG['case_league'])&available.team_name.eq(CFG['case_club'])].iloc[0]
            if case.team_id not in set(clubs.team_id):process=pd.concat([process,case.to_frame().T],ignore_index=True)
        for club in process.itertuples():
            in_cohort=club.team_id in set(clubs.team_id)
            candidates,audit=club_candidates(context,club.team_id)
            if in_cohort:retrieval.append(dict(season=year,team_id=club.team_id,team_name=club.team_name,**audit))
            if len(candidates)<CFG['shortlist_size']:continue
            candidates['cheap_score']=-candidates.value
            ref=candidates.sort_values(['role_activity','player_id'],ascending=[False,True]).head(CFG['shortlist_size'])
            strategies={'previous_activity':ref}
            for name,col in [('similarity','fit'),('cheapest','cheap_score'),('predicted_activity','predicted_activity'),('valuation_gap','valuation_gap')]:
                strategies[name]=matched_selection(candidates,col,ref)
            period='evaluation' if year in CFG['evaluation_seasons'] else ('development' if year==CFG['development_season'] else 'unscored')
            for name,chosen in strategies.items():
                chosen=chosen.copy();chosen['strategy']=name;chosen['period']=period
                chosen['query']=str(year)+'|'+str(club.team_id);chosen['target_club']=club.team_name
                chosen['target_team_id']=club.team_id;chosen['reference_spend']=ref.value.sum()
                if in_cohort:picks.append(chosen)
            if case is not None and club.team_id==case.team_id:
                candidates['pareto_efficient']=pareto_flags(candidates)
                candidates[predcols+['fit','pareto_efficient']+CFG['role_metrics']].sort_values(
                    ['pareto_efficient','fit'],ascending=False).to_csv(OUT/'case_candidates.csv',index=False)
                (OUT/'case_metadata.json').write_text(json.dumps(dict(team_name=club.team_name,team_id=club.team_id,
                    season=year,decision_date=str(pd.Timestamp(year+1,7,1).date()),value_cap_eur=CFG['value_cap_eur'],
                    median_observed_player_value=club.median_value,observed_squad_value=club.observed_squad_value,
                    selection_rule=CFG['case_selection'],in_evaluation_cohort=in_cohort,**audit),indent=2)+'\n')
                incumbent=d[d.team_id.eq(club.team_id)]
                incumbent[['player_name','event_minutes','style_cluster','role_activity']+CFG['role_metrics']].to_csv(OUT/'case_incumbents.csv',index=False)
        print('Club recruitment',year,':',len(clubs),'club scenarios',flush=True)
    full=pd.concat(picks,ignore_index=True)
    keep=['query','period','strategy','target_club','target_team_id','player_id','player_name','team_name','competition',
          'season_start','age','value','reference_spend','fit','style_cluster','role_activity','next_role_activity',
          'next_group','next_event_minutes','predicted_activity','predicted_activity_low','predicted_activity_high',
          'estimated_value','estimated_value_low','estimated_value_high','valuation_gap','value_next']
    full[keep].to_csv(OUT/'shortlists.csv',index=False)
    summarise(full[full.period.ne('unscored')])
    pd.DataFrame(retrieval).to_csv(OUT/'retrieval_audit.csv',index=False)
    pd.DataFrame(metrics).to_csv(OUT/'prediction_metrics.csv',index=False)
    pd.DataFrame(infos).to_csv(OUT/'model_audit.csv',index=False)
    pd.DataFrame(quality).to_csv(OUT/'cluster_quality.csv',index=False)
    pd.DataFrame(clusters).to_csv(OUT/'cluster_profiles.csv',index=False)
    pd.concat(allclubs).to_csv(OUT/'eligible_clubs.csv',index=False)
    pd.concat(predictions).to_parquet(OUT/'player_predictions.parquet',index=False)
    print('Saved club recruitment study to',OUT,flush=True)


def recommend(club,season=2023,cap=3000000,limit=10):
    """Return pre-decision evidence only; never expose or sort on future outcomes."""
    if cap<=0 or limit<1:raise ValueError('cap and limit must be positive')
    if season<CFG['development_season']:raise ValueError('Query season precedes the cluster-development snapshot')
    p=load_profiles();d=p[p.season_start.eq(season)]
    found=d[d.team_name.str.casefold().eq(club.casefold())].team_id.unique()
    if len(found)!=1:raise ValueError('Use one exact club name present in this season')
    k=json.loads((OUT/'cluster_choice.json').read_text())['k']
    context=year_context(p,season,k)
    rows,audit=club_candidates(context,found[0],cap)
    rows['pareto_efficient']=pareto_flags(rows)
    cols=['player_name','team_name','competition','age','value','fit','role_activity','predicted_activity',
          'predicted_activity_low','predicted_activity_high','estimated_value','estimated_value_low',
          'estimated_value_high','valuation_gap','style_cluster','pareto_efficient']
    return rows.sort_values(['pareto_efficient','fit'],ascending=False).head(limit)[cols],dict(club=club,season=season,
        decision_date=str(pd.Timestamp(season+1,7,1).date()),value_cap_eur=cap,**audit)


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--club');ap.add_argument('--season',type=int,default=2023)
    ap.add_argument('--cap',type=float,default=3000000);ap.add_argument('--limit',type=int,default=10);ap.add_argument('--output',type=Path)
    args=ap.parse_args()
    if args.cap<=0 or args.limit<1:ap.error('cap and limit must be positive')
    with threadpool_limits(limits=2):
        if args.club:
            result,meta=recommend(args.club,args.season,args.cap,args.limit)
            print(meta);print(result.round(3).to_string(index=False))
            if args.output:result.to_csv(args.output,index=False)
        else:run()
