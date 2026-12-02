"""Historical scouting query, using LSH proposals and exact hybrid reranking.

Example: python analysis/find_alternatives.py --target 'K. Mbappé' --season 2023
The season_start 2023 snapshot is available on 1 July 2024. Does not display or
use future outcomes in the query. --rerank fits the basic ridge using past labels.
"""
import argparse
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from panna.scouting import Representation,HybridLSH
from panna.cluster_search import ClusterSearch
from analysis.scouting_pipeline import CFG,fit_ranker


def find(target,season=2023,max_value=5e6,limit=10,rerank=False,search='lsh'):
    p=pd.read_parquet(ROOT/'data/scouting/profiles.parquet')
    d=p[p.season_start.eq(season)].reset_index(drop=True)
    if d.empty:raise ValueError('Season is not present in the frozen snapshot')
    hit=d[d.player_id.eq(target)|d.player_name.str.casefold().eq(target.casefold())]
    if len(hit)!=1:raise ValueError('Supply one exact player name or player_id in this season')
    i=hit.index[0];t=hit.iloc[0]
    rep=Representation(d);U,C=rep.transform(d)
    options={}
    if search=='lsh':
        index=HybridLSH(U,C,**CFG['lsh'])
    elif search=='kmeans':
        extension=json.loads((ROOT/'course_extension_protocol.json').read_text())
        if season<=extension['development_season']:
            raise ValueError('Selected cluster routing is available only after its development season')
        choice=json.loads((ROOT/'results/scouting/cluster_selection.json').read_text())
        index=ClusterSearch(U,C,**extension['clustering'])
        options['probes']=choice['probes']
    else:
        raise ValueError('search must be lsh or kmeans')
    allowed=(d.group.eq(t.group)&d.player_id.ne(t.player_id)&d.value.gt(0)&d.value.le(max_value)&d.age.between(*CFG['candidate_age'])).to_numpy()
    ids,sim,nc=index.query(U[i],C[i],max(limit,CFG['candidate_retrieval_pool']),allowed,**options)
    rows=d.iloc[ids].copy();rows['target_similarity']=sim
    if rerank and len(rows):
        train=pd.read_parquet(ROOT/'results/scouting/training_pairs.parquet')
        train=train[train.season_start.lt(season)&train.y.notna()]
        if len(train)<50:raise ValueError('Insufficient previous-season training pairs for reranking')
        assert (train.decision_date+pd.DateOffset(years=1)).max()<=t.decision_date
        rows['predicted_log_value_growth']=fit_ranker(train,False).predict(rows)
        rows=rows.sort_values('predicted_log_value_growth',ascending=False)
    cols=['player_name','team_name','competition','age','value','target_similarity',
          'passes_p90','dribbles_p90','shots_p90']
    if rerank:cols+=['predicted_log_value_growth']
    return rows.head(limit)[cols],dict(target=t.player_name,decision_date=str(t.decision_date.date()),
                                     eligible=int(allowed.sum()),examined=nc,returned=min(limit,len(rows)),search=search,**options)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--target',required=True);ap.add_argument('--season',type=int,default=2023)
    ap.add_argument('--max-value',type=float,default=5e6);ap.add_argument('--limit',type=int,default=10)
    ap.add_argument('--rerank',action='store_true');ap.add_argument('--output',type=Path)
    ap.add_argument('--search',choices=['lsh','kmeans'],default='lsh')
    args=ap.parse_args()
    if args.limit<1 or args.max_value<=0:ap.error('limit and max-value must be positive')
    with threadpool_limits(limits=2):r,meta=find(args.target,args.season,args.max_value,args.limit,args.rerank,args.search)
    print(meta);print(r.round(3).to_string(index=False))
    if args.output:r.to_csv(args.output,index=False)


if __name__=='__main__':main()
