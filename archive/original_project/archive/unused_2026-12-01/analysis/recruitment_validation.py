"""Outcome-recovery and chronological recruitment experiments (2026-12-01).

Run from football_scouting:
  OMP_NUM_THREADS=2 /opt/anaconda3/bin/python3 analysis/recruitment_validation.py

Uses cached profiles and the downloaded valuation export. Writes only to
results/recruitment_validation/. Existing results/caches are not overwritten.
Candidate models and hyperparameters are fixed below, not tuned on later years.
2020-2022 is the comparison period; 2023-2024 is later confirmation, with
expanding-window refits using only outcomes available at each July cutoff.
These seasons have been explored elsewhere in the project: not a pristine holdout.
"""
import os
os.environ.setdefault('OMP_NUM_THREADS', '2')
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import Ridge
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_squared_error

ROOT = Path(__file__).resolve().parents[1]
CACHE = Path(os.environ.get('PANNA_CACHE', str(Path.home() / '.cache/pannadata'))) / 'processed'
OUT = ROOT / 'results/recruitment_validation'
SEED = 41
BASE = ['age', 'age2', 'log_value', 'log_minutes']
STYLE = ['sim_star_z', 'sim_median_z']
HISTORY = ['prior_value_growth', 'prior_value_missing', 'current_value_age_days']
EVENTS = ['shots_p90', 'goals_p90', 'assists_p90', 'key_passes_p90', 'dribbles_p90',
          'progressive_passes_p90', 'passes_p90', 'pass_accuracy', 'tackles_p90',
          'interceptions_p90', 'recoveries_p90', 'aerials_p90', 'aerials_won_share',
          'xt_pass_p90', 'xt_carry_p90']
MODELS = {'ridge_basics': ('ridge', BASE), 'ridge_plus_style': ('ridge', BASE + STYLE),
          'boost_basics': ('boost', BASE), 'boost_plus_style': ('boost', BASE + STYLE),
          'boost_plus_style_events': ('boost', BASE + STYLE + EVENTS)}
# Added as an exploratory follow-up after the initial five-model comparison.
MODELS['boost_plus_style_history'] = ('boost', BASE + STYLE + HISTORY)


def lookup(queries, history):
    """Most recent nonnegative value <= cutoff, strictly less than 365 days old.

    No event-profile requirement at follow-up; no carried-forward stale values.
    queries needs tm_id, cutoff. Returns value and the actual observation date.
    """
    q = queries[['tm_id', 'cutoff']].copy()
    q['cutoff'] = pd.to_datetime(q.cutoff).astype('datetime64[ns]')
    q['_row'] = np.arange(len(q))
    h = history[['tm_id', 'date', 'market_value_in_eur']].dropna().copy()
    h['date'] = pd.to_datetime(h.date).astype('datetime64[ns]')
    h = h[h.market_value_in_eur.ge(0)]
    if h.groupby(['tm_id', 'date']).market_value_in_eur.nunique().gt(1).any():
        raise ValueError('Conflicting valuation records for a player/date')
    h = h.drop_duplicates(['tm_id', 'date']).sort_values('date')
    m = pd.merge_asof(q[q.tm_id.notna()].sort_values('cutoff'), h,
                     left_on='cutoff', right_on='date', by='tm_id', direction='backward')
    fresh = (m.cutoff - m.date).dt.days.lt(365)
    m['observed_value'] = m.market_value_in_eur.where(fresh)
    m['observed_date'] = m.date.where(fresh)
    result = m.set_index('_row')[['observed_value', 'observed_date']].reindex(range(len(q)))
    result.index = queries.index
    return result


def check_lookup():
    # Future observations, stale records, exact cutoff, zero, and missing IDs.
    h = pd.DataFrame({'tm_id': ['a', 'a', 'b', 'c', 'd'],
                      'date': pd.to_datetime(['2020-06-01', '2020-07-02', '2018-01-01', '2020-07-01', '2020-06-01']),
                      'market_value_in_eur': [10, 999, 20, 30, 0]})
    q = pd.DataFrame({'tm_id': ['a', 'b', 'c', 'd', None], 'cutoff': pd.Timestamp('2020-07-01')})
    r = lookup(q, h)
    assert r.observed_value.iloc[0] == 10 and pd.isna(r.observed_value.iloc[1])
    assert r.observed_value.iloc[2] == 30 and r.observed_value.iloc[3] == 0
    assert pd.isna(r.observed_value.iloc[4])


def model(kind, cols):
    preprocess = ColumnTransformer([
        ('num', make_pipeline(SimpleImputer(strategy='median'), StandardScaler()), cols),
        ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), ['competition', 'group'])])
    estimator = Ridge(alpha=20) if kind == 'ridge' else HistGradientBoostingRegressor(
        max_iter=150, max_leaf_nodes=15, min_samples_leaf=40, learning_rate=.05,
        l2_regularization=10, early_stopping=False, random_state=SEED)
    return make_pipeline(preprocess, estimator)


def selected(d, score):
    return d.sort_values([score, 'player_id'], ascending=[False, True]).groupby(
        ['season_start', 'group'], sort=False).head(10)


def stats(d, outcome='value_direct'):
    growth = d[outcome] / d.value - 1
    return dict(n=len(d), observed=int(growth.notna().sum()), coverage=growth.notna().mean(),
                median_growth=growth.median(), mean_growth=growth.mean(),
                mean_price_eur=d.value.mean(), mean_gain_eur=(d[outcome]-d.value).mean(),
                # Missing = complete loss is deliberately pessimistic sensitivity, not an estimate.
                median_growth_missing_total_loss=growth.fillna(-1).median())


def paired_cluster_ci(a, b, iterations=2000):
    """Paired difference in mean log growth, bootstrap by player across seasons.
    a,b: selected rows with player_id and y; shared players share bootstrap weights.
    This conditions on trained models and observed labels, not full training uncertainty.
    """
    a, b = a.dropna(subset=['y']), b.dropna(subset=['y'])
    ids = pd.Index(sorted(set(a.player_id) | set(b.player_id)))
    def totals(d):
        g = d.groupby('player_id').y.agg(['sum', 'count']).reindex(ids, fill_value=0)
        return g['sum'].values, g['count'].values
    sa, na = totals(a); sb, nb = totals(b)
    rng = np.random.default_rng(SEED)
    diffs = []
    for _ in range(iterations):
        w = np.bincount(rng.integers(len(ids), size=len(ids)), minlength=len(ids))
        if w @ na and w @ nb:
            diffs.append(w @ sa / (w @ na) - w @ sb / (w @ nb))
    return dict(difference=a.y.mean()-b.y.mean(), low=np.quantile(diffs,.025), high=np.quantile(diffs,.975))


def write_report():
    coverage = json.loads((OUT/'coverage.json').read_text())
    corrections = pd.read_csv(OUT/'outcome_correction.csv')
    summary = pd.read_csv(OUT/'ranking_summary.csv')
    intervals = pd.read_csv(OUT/'paired_player_bootstrap.csv')
    columns = ['period','strategy','n','observed','coverage','median_growth',
               'mean_price_eur','mean_gain_eur','median_growth_missing_total_loss']
    text = '''RECRUITMENT PERFORMANCE TESTS - 1 DECEMBER 2026

Scope: market-value growth and shortlist ranking. These tests do not establish
match-performance gains, realised transfer profit, or causal signing effects.

MAIN FINDINGS
Direct valuation-history lookup recovers 3,707 outcomes: 7,213/11,517 (62.6%)
becomes 10,920/11,517 (94.8%). All previously observed values are reproduced.
The original star-like shortlist's median growth falls from 25% to 12.5%; the
eligible pool falls from 20% to 0%. Missing outcomes had inflated the estimates.

Age, starting value, minutes, league and role provide a strong ranking baseline.
Adding style to that baseline gives a small, statistically uncertain benefit.
More event features and valuation-history features do not give a clear shortlist
improvement. Do not select a more complex model just because it has more inputs.

A useful exploratory workflow is: keep the most star-like quarter within each
role, then rank those candidates using the simple ridge model. This retains a
style requirement while improving over ranking solely by star-likeness.
The filter is to the average of ten expensive players in the role, not a
validated replacement for a particular named player or a particular club.

METHOD
Candidate eligibility: original budget <= EUR 5m, ages 21-28, reliable event
profile, rating present, expensive top-ten targets excluded. Ratings are used
only for legacy eligibility/comparison, not as predictors in the new models.
Ten candidates per role and selection year, with six roles. Missing outcomes
do not remove a candidate from the ranking; coverage is reported separately.

Dates: season_start 2023 corresponds to selection on 1 July 2024, evaluated
on 1 July 2025. Season_start 2024 corresponds to selection on 1 July 2025,
evaluated on 1 July 2026. Comparison seasons 2020-2022 correspond to selection
summers 2021-2023. Models are refit at each cutoff using only earlier seasons
whose outcome cutoff is at or before that decision date. Preprocessing is
fitted only on those training rows. No retrospective cheap-league filter or
imputed teammate-value predictors are used.

The outcome is the latest observed valuation on or before the evaluation date,
strictly less than 365 days old. No stale carried-forward or model-estimated
values are used as outcomes. Predictive models fit log(1 + next value) minus
log(1 + starting value). Growth in the tables is next value / starting value - 1.

The lookup-only comparison preserves the old sample. For model comparisons,
110 duplicate player-season rows are removed by keeping the largest event-minute
spell. The full 2019 season is excluded: COVID-delayed games ended after its July
decision date and contaminated season-wide feature normalisation/targets.

INTERPRETATION AND LIMITS
All of this is exploratory: these seasons have already been studied elsewhere
in the project, so they are not a pristine holdout. The history model and
style-filtered strategies were added as follow-ups after the initial comparison.
No hyperparameter search was performed. The large improvement over similarity
alone does not demonstrate that style is better than a basic value-growth model.

Strategies choose players at different average starting values; the same EUR 5m
ceiling is not an equal total spending budget. Growth percentages and EUR gains
answer different questions. Transfermarkt values are estimates, not transaction
prices; fees, wages, availability and contract terms are outside this test.

Paired intervals resample players jointly across the two strategies and seasons
(2,000 replicates), preserving repeated-player dependence. They condition on
trained models and observed labels; they do not capture all model-selection,
league/year shock or missing-outcome uncertainty. Median growth is reported on
observed outcomes. The final sensitivity column assigns every missing outcome
a 100% loss; this is a stress test, not an estimate of missing players' values.

RECOMMENDED NEXT STEP
Integrate the direct follow-up lookup before using any old backtest headline.
Keep similarity search as the candidate-retrieval stage, with a simple ranking
model as an optional second stage. Compare against basics-only within exactly
the same candidate pool, then freeze this design for independent evaluation.
Expand player matching in weakly covered leagues after the outcome fix; do not
add more unrelated analyses to improve the report's apparent scope.

Files below are experimental outputs. Original backtest files, notebooks and
the shared cache have not been overwritten.

COVERAGE AUDIT
'''
    text += json.dumps(coverage,indent=2)
    text += '\n\nFIXED-STRATEGY LOOKUP COMPARISON\n' + corrections.round(4).to_string(index=False)
    text += '\n\nCHRONOLOGICAL RANKING COMPARISON (growth/coverage are fractions)\n'
    text += summary[columns].round(4).to_string(index=False)
    text += '\n\nPAIRED DIFFERENCES IN MEAN LOG GROWTH (95% intervals)\n'
    text += intervals.round(4).to_string(index=False)
    text += '\n\nReproduce: OMP_NUM_THREADS=2 /opt/anaconda3/bin/python3 analysis/recruitment_validation.py\n'
    (OUT/'assessment.txt').write_text(text)


def main():
    check_lookup()
    OUT.mkdir(parents=True, exist_ok=True)
    source = next((p for p in [ROOT/'data/downloads/transfermarkt_kit_2/downloads/player_valuations.csv.gz',
                              ROOT/'data/downloads/transfermarkt_kit/downloads/player_valuations.csv.gz',
                              ROOT/'download_kit 2/downloads/player_valuations.csv.gz',
                              ROOT/'download_kit/downloads/player_valuations.csv.gz',
                              ROOT/'data/transfermarkt/player_valuations.csv.gz'] if p.exists()))
    h = pd.read_csv(source, dtype={'player_id': str}).rename(columns={'player_id': 'tm_id'})
    h['date'] = pd.to_datetime(h.date)
    p = pd.read_parquet(CACHE/'moneyball_all.parquet')
    p = p[p.season_start.between(2016,2024)].copy()
    links = pd.read_csv(CACHE/'tm_link.csv', dtype=str)
    p = p.merge(links, on='player_id', how='left', validate='many_to_one')
    p['decision_date'] = pd.to_datetime((p.season_start+1).astype(str)+'-07-01')
    p['cutoff'] = pd.to_datetime((p.season_start+2).astype(str)+'-07-01')
    direct = lookup(p, h)
    p['value_direct'] = direct.observed_value
    p['value_date'] = direct.observed_date
    current = lookup(p.assign(cutoff=p.decision_date), h)
    prior = lookup(p.assign(cutoff=p.decision_date-pd.DateOffset(years=1)), h)
    p['prior_value_growth'] = np.log1p(current.observed_value) - np.log1p(prior.observed_value)
    p['prior_value_missing'] = prior.observed_value.isna().astype(int)
    p['current_value_age_days'] = (p.decision_date-current.observed_date).dt.days
    valid=p.value.notna()
    assert np.isclose(p.loc[valid,'value'],current.loc[valid,'observed_value']).all()
    assert (p.loc[p.value_direct.notna(),'value_date'] <= p.loc[p.value_direct.notna(),'cutoff']).all()
    # Reproduce original eligibility exactly; the cached rating is only an eligibility
    # condition and a legacy comparator, never an input to the predictive models.
    d = p[p.value.gt(0) & p.value.le(5e6) & ~p.is_top & p.age.between(21,28)
          & p.net.notna() & p.sim_star_z.notna()].copy()
    d['y'] = np.log1p(d.value_direct) - np.log1p(d.value)
    d['log_value'], d['log_minutes'] = np.log(d.value), np.log(d.event_minutes)
    d['age2'] = d.age**2
    d['youngest'], d['cheapest'] = -d.age, -d.log_value
    d['net_z'] = d.groupby(['season_start','group']).net.transform(lambda s:(s-s.mean())/s.std())
    d['legacy_combo'] = d.sim_star_z + d.net_z
    orig = d[d.season_start.le(2023)]
    coverage = dict(pool=len(orig), old_observed=int(orig.value_next.notna().sum()),
                    direct_observed=int(orig.value_direct.notna().sum()),
                    newly_observed=int((orig.value_next.isna() & orig.value_direct.notna()).sum()),
                    zero_outcomes=int(orig.value_direct.eq(0).sum()),
                    old_values_not_reproduced=int((orig.value_next.notna() & ~np.isclose(orig.value_next,orig.value_direct,equal_nan=True)).sum()))
    rows=[]
    for name, score in [('pool',None),('star_like','sim_star_z'),('rating','net'),('star_plus_rating','legacy_combo')]:
        picks = orig if score is None else selected(orig,score)
        for label,outcome in [('original','value_next'),('direct','value_direct')]:
            rows.append(dict(strategy=name,lookup=label,**stats(picks,outcome)))
    correction = pd.DataFrame(rows)
    correction.to_csv(OUT/'outcome_correction.csv',index=False)
    print('COVERAGE',coverage,flush=True)
    print(correction.round(4).to_string(index=False),flush=True)
    # Original pool includes a few multi-league player-season rows. Preserve it
    # above for the lookup-only comparison, but count a candidate once below.
    coverage['duplicate_player_seasons_removed_for_models'] = int(d.duplicated(['player_id','season_start']).sum())
    d = d.sort_values(['event_minutes','competition']).drop_duplicates(['player_id','season_start'],keep='last')
    # COVID delayed 2019/20 matches beyond July 2020. Cached season-wide style
    # normalisation/targets include those games; exclude the entire season.
    late = pd.to_datetime(p.last_date) > p.decision_date
    invalid_seasons = sorted(p.loc[late,'season_start'].unique().tolist())
    coverage['seasons_excluded_from_models_for_late_features'] = invalid_seasons
    d = d[~d.season_start.isin(invalid_seasons)].copy()
    assert (pd.to_datetime(d.last_date) <= d.decision_date).all()
    folds=[]
    for year in range(2020,2025):
        train=d[d.season_start.lt(year) & d.y.notna()].copy()
        test=d[d.season_start.eq(year)].copy()
        assert train.cutoff.max() <= test.decision_date.min()
        for name,(kind,cols) in MODELS.items():
            fit=model(kind,cols).fit(train,train.y)
            test[name]=fit.predict(test)
        folds.append(test)
        print(f'Finished season {year}: train {len(train)}, candidates {len(test)}',flush=True)
    f=pd.concat(folds)
    strategies={'star_like':'sim_star_z','youngest':'youngest','cheapest':'cheapest',**{k:k for k in MODELS}}
    similar = f.sim_star_z >= f.groupby(['season_start','group']).sim_star_z.transform(lambda s:s.quantile(.75))
    assert f[similar].groupby(['season_start','group']).size().min() >= 10
    f['history_similar_quartile'] = f.boost_plus_style_history.where(similar,-np.inf)
    strategies['history_similar_quartile'] = 'history_similar_quartile'
    f['ridge_similar_quartile'] = f.ridge_plus_style.where(similar,-np.inf)
    strategies['ridge_similar_quartile'] = 'ridge_similar_quartile'
    f[['player_id','season_start','group','competition','value','value_direct','y',*MODELS]].to_parquet(
        OUT/'walk_forward_predictions.parquet',index=False)
    summaries=[]; picks_all=[]; predictive=[]; intervals=[]
    for period, years in [('comparison_2020_2022',[2020,2021,2022]),('confirmation_2023_2024',[2023,2024])]:
        sub=f[f.season_start.isin(years)]
        selections={'pool':sub,**{name:selected(sub,score) for name,score in strategies.items()}}
        for name,picks in selections.items():
            summaries.append(dict(period=period,strategy=name,**stats(picks)))
            picks_all.append(picks.assign(strategy=name,period=period))
        for name in MODELS:
            obs=sub.dropna(subset=['y'])
            predictive.append(dict(period=period,model=name,n=len(obs),
                                   rmse=np.sqrt(mean_squared_error(obs.y,obs[name]))))
        for a,b in [('ridge_plus_style','ridge_basics'),('boost_plus_style','boost_basics'),
                    ('boost_plus_style_events','boost_plus_style'),('boost_plus_style','star_like'),
                    ('ridge_plus_style','star_like'),('boost_plus_style_history','boost_plus_style'),
                    ('history_similar_quartile','star_like'),('ridge_similar_quartile','star_like')]:
            intervals.append(dict(period=period,a=a,b=b,**paired_cluster_ci(selections[a],selections[b])))
    summary=pd.DataFrame(summaries)
    summary.to_csv(OUT/'ranking_summary.csv',index=False)
    pd.DataFrame(predictive).to_csv(OUT/'prediction_errors.csv',index=False)
    pd.DataFrame(intervals).to_csv(OUT/'paired_player_bootstrap.csv',index=False)
    picks=pd.concat(picks_all)
    cols=['period','strategy','player_id','player_name','competition','group','season_start','age',
          'value','value_next','value_direct','value_date','decision_date','cutoff','y']
    picks[cols].to_csv(OUT/'shortlists.csv',index=False)
    by_year=[]
    for (strategy,year),g in picks.groupby(['strategy','season_start']):
        by_year.append(dict(strategy=strategy,season_start=year,**stats(g)))
    pd.DataFrame(by_year).to_csv(OUT/'ranking_by_year.csv',index=False)
    (OUT/'coverage.json').write_text(json.dumps(coverage,indent=2)+'\n')
    write_report()
    print('\nRANKINGS\n',summary.round(4).to_string(index=False),flush=True)
    print('\nERRORS\n',pd.DataFrame(predictive).round(4).to_string(index=False),flush=True)
    print('\nPAIRED CI (mean log growth)\n',pd.DataFrame(intervals).round(4).to_string(index=False),flush=True)


if __name__=='__main__':
    main()
