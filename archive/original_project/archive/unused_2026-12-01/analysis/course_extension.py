"""One scouting question, two course topics and an explicit supervised-ML test.

Run after scouting_pipeline.py. Select the cluster probe count on 2022 only,
then evaluate the exact same 2023/24 queries as the original LSH benchmark.
"""
import json
from pathlib import Path
import sys
import time
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from panna.scouting import Representation, HybridLSH, similarities, top_indices
from panna.cluster_search import ClusterSearch, davies_bouldin
from analysis.scouting_pipeline import fit_ranker

OUT = ROOT / 'results/scouting'
CONFIG = json.loads((ROOT / 'course_extension_protocol.json').read_text())
ORIGINAL = json.loads((ROOT / 'scouting_protocol.json').read_text())


def benchmark_year(p, year, probes, evaluation=False):
    d = p[p.season_start.eq(year)].reset_index(drop=True)
    U, C = Representation(d).transform(d)
    t = time.perf_counter()
    cluster = ClusterSearch(U, C, **CONFIG['clustering'])
    cluster_build = time.perf_counter() - t
    quality = dict(season=year, k=CONFIG['clustering']['k'], rows=len(d),
                   occupied_clusters=len(np.unique(cluster.labels)), inertia=cluster.inertia,
                   davies_bouldin=davies_bouldin(U, cluster.labels),
                   iterations=cluster.iterations, build_seconds=cluster_build)
    t = time.perf_counter()
    lsh = HybridLSH(U, C, **ORIGINAL['lsh'])
    lsh_build = time.perf_counter() - t
    if evaluation:
        previous = pd.read_csv(OUT / 'retrieval_queries.csv')
        ids = previous[previous.season.eq(year)].player_id
        queries = d.index[d.player_id.isin(ids)].to_numpy()
        assert len(queries) == len(ids), 'Must reuse all original evaluation queries'
    else:
        rng = np.random.default_rng(CONFIG['clustering']['seed'])
        queries = np.concatenate([rng.choice(g.index, min(len(g), CONFIG['queries_per_role']), replace=False)
                                  for _, g in d.groupby('group')])
    rows = []
    for i in queries:
        allowed = (d.group.eq(d.group.iloc[i]) & d.player_id.ne(d.player_id.iloc[i])).to_numpy()
        ix = np.flatnonzero(allowed)
        exact_times = []
        for _ in range(3):
            t = time.perf_counter()
            scores = similarities(U[i:i+1], C[i:i+1], U[ix], C[ix])[2][0]
            exact = ix[top_indices(scores, 10)]
            exact_times.append(1000 * (time.perf_counter() - t))
        for method, count in [('lsh', 0)] + [('kmeans', q) for q in probes]:
            times = []
            for _ in range(3):
                t = time.perf_counter()
                if method == 'lsh':
                    got, _, nc = lsh.query(U[i], C[i], 10, allowed)
                else:
                    got, _, nc = cluster.query(U[i], C[i], 10, allowed, probes=count)
                times.append(1000 * (time.perf_counter() - t))
            rows.append(dict(season=year, player_id=d.player_id.iloc[i], role=d.group.iloc[i],
                             method=method, probes=count, pool=len(ix), examined=nc,
                             examined_fraction=nc / len(ix), recall10=len(set(got) & set(exact)) / len(exact),
                             query_ms=np.median(times), exact_ms=np.median(exact_times),
                             build_seconds=lsh_build if method == 'lsh' else cluster_build))
    target_checks = []
    if evaluation:
        targets = pd.read_csv(OUT / 'targets.csv')
        for target in targets[targets.season_start.eq(year)].target_id:
            i = d.index[d.player_id.eq(target)][0]
            allowed = (d.group.eq(d.group.iloc[i]) & d.player_id.ne(target) & d.value.gt(0)
                       & d.value.le(ORIGINAL['candidate_value_cap_eur'])
                       & d.age.between(*ORIGINAL['candidate_age'])).to_numpy()
            ix = np.flatnonzero(allowed)
            scores = similarities(U[i:i+1], C[i:i+1], U[ix], C[ix])[2][0]
            exact = ix[top_indices(scores, ORIGINAL['candidate_retrieval_pool'])]
            got, _, nc = cluster.query(U[i], C[i], len(exact), allowed, probes=probes[0])
            target_checks.append(dict(season=year, target_id=target, pool=len(ix), examined=nc,
                                      returned=len(got), recall50=len(set(got)&set(exact))/len(exact)))
    return pd.DataFrame(rows), quality, target_checks


def clustering_evaluation(p):
    dev, quality, _ = benchmark_year(p, CONFIG['development_season'], CONFIG['probe_grid'])
    dev.to_csv(OUT / 'cluster_development_queries.csv', index=False)
    means = dev[dev.method.eq('kmeans')].groupby('probes').recall10.mean()
    chosen = int(means[means.ge(CONFIG['minimum_development_recall'])].index.min())
    selection = dict(probes=chosen, development_recall=float(means.loc[chosen]),
                     rule=CONFIG['selection_rule'], chosen_using_season=CONFIG['development_season'])
    # Save the decision BEFORE running either later season.
    (OUT / 'cluster_selection.json').write_text(json.dumps(selection, indent=2) + '\n')
    print('Development-only cluster selection:', selection, flush=True)
    all_rows = [dev]; qualities = [quality]; target_checks = []
    for year in CONFIG['evaluation_seasons']:
        rows, q, checks = benchmark_year(p, year, [chosen], evaluation=True)
        all_rows.append(rows); qualities.append(q)
        target_checks.extend(checks)
    detail = pd.concat(all_rows, ignore_index=True)
    detail.to_csv(OUT / 'cluster_retrieval_queries.csv', index=False)
    detail.groupby(['season', 'method', 'probes']).agg(
        queries=('recall10', 'size'), recall10=('recall10', 'mean'),
        examined_fraction=('examined_fraction', 'mean'), query_ms=('query_ms', 'median'),
        exact_ms=('exact_ms', 'median'), build_seconds=('build_seconds', 'first')
    ).reset_index().to_csv(OUT / 'cluster_retrieval_summary.csv', index=False)
    pd.DataFrame(qualities).to_csv(OUT / 'cluster_quality.csv', index=False)
    pd.DataFrame(target_checks).to_csv(OUT / 'cluster_target_retrieval.csv', index=False)


def prediction_diagnostics():
    pairs = pd.read_parquet(OUT / 'training_pairs.parquet')
    predictions = []; metrics = []; coefficients = []
    for year in ORIGINAL['development_seasons'] + ORIGINAL['evaluation_seasons']:
        train = pairs[pairs.season_start.lt(year) & pairs.y.notna()].copy()
        test = pairs[pairs.season_start.eq(year)].copy()
        assert (train.decision_date + pd.DateOffset(years=1)).max() <= test.decision_date.min()
        train_weight = 1 / train.groupby(['player_id', 'season_start']).player_id.transform('size')
        test['zero_change'] = 0.0
        test['training_mean'] = np.average(train.y, weights=train_weight)
        for label, style in [('ridge_basics', False), ('ridge_similarity', True)]:
            model = fit_ranker(train, style)
            test[label] = model.predict(test)
            names = model.steps[0][1].get_feature_names_out()
            for feature, coefficient in zip(names, model.steps[-1][1].coef_):
                coefficients.append(dict(season=year, model=label, feature=feature, coefficient=coefficient))
        valid = test[test.y.notna()].copy()
        weights = 1 / valid.groupby(['player_id', 'season_start']).player_id.transform('size')
        for label in ['zero_change', 'training_mean', 'ridge_basics', 'ridge_similarity']:
            error = valid[label] - valid.y
            metrics.append(dict(season=year, model=label,
                                observed_players=valid.player_id.nunique(), eligible_players=test.player_id.nunique(),
                                coverage=valid.player_id.nunique() / test.player_id.nunique(),
                                mae=np.average(abs(error), weights=weights),
                                rmse=np.sqrt(np.average(error**2, weights=weights))))
        predictions.append(test[['player_id', 'season_start', 'y', 'target_similarity',
                                 'zero_change', 'training_mean', 'ridge_basics', 'ridge_similarity']])
    pd.DataFrame(metrics).to_csv(OUT / 'prediction_metrics.csv', index=False)
    pd.DataFrame(coefficients).to_csv(OUT / 'ridge_coefficients.csv', index=False)
    pd.concat(predictions, ignore_index=True).to_parquet(OUT / 'prediction_diagnostics.parquet', index=False)


def main():
    p = pd.read_parquet(ROOT / 'data/scouting/profiles.parquet')
    with threadpool_limits(limits=2):
        clustering_evaluation(p)
        prediction_diagnostics()
    (OUT / 'course_extension_protocol_used.json').write_text(json.dumps(CONFIG, indent=2) + '\n')
    print('Course-method extension and ML diagnostics complete.', flush=True)


if __name__ == '__main__':
    main()
