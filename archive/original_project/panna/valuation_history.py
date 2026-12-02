"""Dated, observed valuations independent of event-data coverage."""
from pathlib import Path
import os
import numpy as np
import pandas as pd


def history_path():
    root = Path(__file__).resolve().parents[1]
    paths = [Path(os.environ['TM_VALUATIONS'])] if 'TM_VALUATIONS' in os.environ else []
    paths += [root/'data/downloads/transfermarkt_kit_2/downloads/player_valuations.csv.gz',
              root/'data/downloads/transfermarkt_kit/downloads/player_valuations.csv.gz',
              root/'download_kit 2/downloads/player_valuations.csv.gz',
              root/'download_kit/downloads/player_valuations.csv.gz',
              root/'data/transfermarkt/player_valuations.csv.gz',
              root/'data/scouting/valuations.parquet']
    return next(p for p in paths if p.exists())


def read_history(path=None):
    path = Path(path or history_path())
    h = pd.read_parquet(path) if path.suffix=='.parquet' else pd.read_csv(path,dtype={'player_id':str})
    h = h.rename(columns={'player_id':'tm_id'})
    h['tm_id'] = h.tm_id.astype(str)
    h['date'] = pd.to_datetime(h.date).astype('datetime64[ns]')
    return h[['tm_id','date','market_value_in_eur']]


def lookup(queries, history):
    """Last observed nonnegative value <= cutoff, less than 365 days old.

    Preserve query order/index; missing IDs or stale values remain missing.
    Reject conflicting values for one identity/date instead of choosing silently.
    """
    q=queries[['tm_id','cutoff']].copy()
    q['cutoff']=pd.to_datetime(q.cutoff).astype('datetime64[ns]')
    q['_row']=np.arange(len(q))
    h=history[['tm_id','date','market_value_in_eur']].dropna().copy()
    h['date']=pd.to_datetime(h.date).astype('datetime64[ns]')
    h=h[h.market_value_in_eur.ge(0)]
    if h.groupby(['tm_id','date']).market_value_in_eur.nunique().gt(1).any():
        raise ValueError('Conflicting valuation records for a player/date')
    h=h.drop_duplicates(['tm_id','date']).sort_values('date')
    m=pd.merge_asof(q[q.tm_id.notna()].sort_values('cutoff'),h,
                    left_on='cutoff',right_on='date',by='tm_id',direction='backward')
    fresh=(m.cutoff-m.date).dt.days.lt(365)
    m['observed_value']=m.market_value_in_eur.where(fresh)
    m['observed_date']=m.date.where(fresh)
    r=m.set_index('_row')[['observed_value','observed_date']].reindex(range(len(q)))
    r.index=queries.index
    return r


def followup(profiles, links, history=None):
    """One-year outcome for the established July-after-season convention."""
    links=links[['player_id','tm_id']].copy()
    links['tm_id']=links.tm_id.astype('string')
    q=profiles[['player_id','season_start']].merge(links,
        on='player_id',how='left',validate='many_to_one')
    q.index=profiles.index
    q['cutoff']=pd.to_datetime((q.season_start+2).astype(str)+'-07-01')
    q['tm_id']=q.tm_id.astype('string').astype(object).where(q.tm_id.notna())
    return lookup(q,read_history() if history is None else history)
