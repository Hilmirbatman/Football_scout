"""Create a documented, executable appendix, including source-code listings."""
from pathlib import Path
import nbformat

ROOT=Path(__file__).resolve().parents[1]


def build():
    md=nbformat.v4.new_markdown_cell;code=nbformat.v4.new_code_cell
    cells=[
        md("# Affordable stylistic alternatives: executable appendix\n\n"
           "DTU 02807 — 1 December 2026. **Draft: author names and actual contribution statements are pending.**\n\n"
           "The notebook reproduces one pipeline: individual player → hybrid LSH candidates → exact reranking → "
           "optional financial ranking. The report is in submission/scouting_report_draft.pdf. "
           "The frozen protocol labels evaluation as chronological, not an untouched holdout.\n\n"
           "**One question:** Can event-based similarity search find affordable stylistic alternatives?\n\n"
           "| Method | Course connection | Role in this question |\n|---|---|---|\n"
           "| MinHash + hyperplane LSH | Week 4, similar items | Retrieve a shortlist without scoring everyone |\n"
           "| K-means + Davies–Bouldin | Week 6, general clustering | Alternative search index; test its accuracy/cost trade-off |\n"
           "| Ridge regression | Independently studied supervised ML | Predict next-year log-value change for optional reranking |\n\n"
           "K-means is unsupervised machine learning; ridge is supervised machine learning. "
           "The project brief prefers two course topics but does not require adding every lecture method. "
           "Report1r.pdf is a separate fake-news example, not football evidence or an instruction to copy its methods."),
        md("## 1. Run instructions and input provenance\n\n"
           "Use Python 3.11–3.13 and install requirements-scouting.txt in a virtual environment. "
           "Open this notebook with that Python kernel and Run All from the football_scouting folder. "
           "The compact derived snapshot is included under data/scouting; no network access or raw event download "
           "is needed. Runtime depends on hardware; the supplied machine finishes in tens of seconds.\n\n"
           "To rebuild the snapshot on the original project machine, run "
           "python analysis/scouting_pipeline.py --prepare; this additionally requires the original processed "
           "pannadata cache and valuation export. Source URLs and file hashes are in the manifest."),
        code("from pathlib import Path\nimport sys, json, subprocess\nimport pandas as pd\n"
             "ROOT = Path.cwd()\n"
             "if not (ROOT / 'scouting_protocol.json').exists():\n    ROOT = ROOT / 'football_scouting'\n"
             "assert (ROOT / 'scouting_protocol.json').exists(), 'Run from the project folder'\n"
             "sys.path.insert(0, str(ROOT))\n"
             "from analysis import scouting_pipeline as pipeline\n"
             "from IPython.display import display, Code\n"
             "manifest = json.loads((ROOT / 'data/scouting/manifest.json').read_text())\n"
             "print(json.dumps(manifest, indent=2))\n"
             "for name, record in manifest['files'].items():\n"
             "    assert pipeline.sha(ROOT / 'data/scouting' / name) == record['sha256']\n"
             "print('Input checksums verified.')"),
        md("## 2. Frozen experiment\n\n"
           "Each player has one main spell per season, at least 900 event minutes, and no features after the July "
           "decision date. The delayed 2019 season is excluded. Models fit only on earlier labels available by the "
           "decision cutoff. Aged 21–28 and EUR 5m filters are applied before searching. "
           "Future values are used only for evaluation and training after their observation horizon."),
        code("protocol = json.loads((ROOT / 'scouting_protocol.json').read_text())\nprint(json.dumps(protocol, indent=2))\n"
             "completed = subprocess.run([sys.executable, '-m', 'unittest', 'discover', '-s', 'tests', '-v'], "
             "cwd=ROOT, capture_output=True, text=True)\n"
             "print(completed.stdout + completed.stderr)\ncompleted.check_returncode()"),
        md("## 3. Reproduce the complete evaluation\n\n"
           "This regenerates cross-season stability, exact-versus-LSH retrieval, archive scaling, and "
           "matched-budget shortlist results. It then runs the documented course extension. "
           "The extension selects cluster probes on 2022 and fixes that choice before evaluating 2023/24; "
           "it was proposed after seeing the original results and is explicitly exploratory."),
        code("completed = subprocess.run([sys.executable, 'analysis/scouting_pipeline.py'], "
             "cwd=ROOT, capture_output=True, text=True)\nprint(completed.stdout)\n"
             "if completed.returncode: print(completed.stderr)\ncompleted.check_returncode()\n"
             "extension = subprocess.run([sys.executable, 'analysis/course_extension.py'], "
             "cwd=ROOT, capture_output=True, text=True)\nprint(extension.stdout)\n"
             "if extension.returncode: print(extension.stderr)\nextension.check_returncode()\n"
             "RESULTS = ROOT / 'results/scouting'"),
        md("## 4. Does playing style persist across seasons and clubs?\n\n"
           "Each query competes only against next-season players in the same broad role. Players absent from "
           "either reliable sample, or changing role, are not in this stability test. Main-club changes are not "
           "independently verified transfers. Report movers and stayers, including the chance baseline."),
        code("stability = pd.read_csv(RESULTS / 'stability_summary.csv')\ndisplay(stability.round(4))"),
        md("## 5. Is LSH faithful and efficient?\n\n"
           "Candidate buckets from two hash families are united, eligibility-filtered, then exactly reranked. "
           "Query timing includes hashing. Index construction is separate. Archive queries exclude the "
           "same player's other seasons. Larger-archive tests measure computation, not predictive performance."),
        code("for filename, group in [('retrieval_queries.csv', 'season'), ('scaling_queries.csv', 'n')]:\n"
             "    d = pd.read_csv(RESULTS / filename)\n    d['examined_fraction'] = d.candidates / d.pool\n"
             "    display(d.groupby(group).agg(queries=('recall10','size'), recall10=('recall10','mean'), "
             "examined_fraction=('examined_fraction','mean'), exact_ms=('exact_ms','median'), "
             "lsh_ms=('lsh_ms','median'), build_seconds=('build_seconds','first')).round(4))\n"
             "display(pd.read_csv(RESULTS / 'target_retrieval.csv').groupby('season_start').recall50.mean())"),
        md("## 5b. Second course topic: clustering as a search method\n\n"
           "Our implementation initialises centroids using k-means++, assigns each available style vector to its "
           "nearest centroid, then recomputes means. It keeps the best of three runs by within-cluster squared distance. "
           "We fix k=32 as an index partition count, not a claim that there are 32 football roles. At query time, "
           "we search the nearest p centroids, apply the same role filter and rerank with the same hybrid similarity. "
           "Searching all 32 clusters recovers exact search. Both indices see only profiles available at the snapshot.\n\n"
           "On 2022 only, try p in {1,2,4,8,16,32}; choose the smallest reaching 98% mean recall@10. "
           "Then reuse the original 300 later-season queries. Davies–Bouldin measures within-cluster scatter relative "
           "to separation (lower is better); it is a geometric diagnostic, not replacement quality. "
           "The index partitions only the continuous features, so it can miss neighbours favoured by action-zone Jaccard."),
        code("extension_protocol = json.loads((ROOT / 'course_extension_protocol.json').read_text())\n"
             "choice = json.loads((RESULTS / 'cluster_selection.json').read_text())\nprint(choice)\n"
             "cluster_results = pd.read_csv(RESULTS / 'cluster_retrieval_summary.csv')\n"
             "display(cluster_results.round(4))\ndisplay(pd.read_csv(RESULTS / 'cluster_quality.csv').round(3))\n"
             "display(pd.read_csv(RESULTS / 'cluster_target_retrieval.csv').groupby('season').agg("
             "targets=('target_id','size'), recall50=('recall50','mean'), minimum_returned=('returned','min')))"),
        code("import os, tempfile\nos.environ.setdefault('MPLCONFIGDIR', str(Path(tempfile.gettempdir()) / 'scouting-matplotlib'))\n"
             "import matplotlib.pyplot as plt\n"
             "dev = cluster_results[(cluster_results.season == 2022) & (cluster_results.method == 'kmeans')]\n"
             "fig, ax = plt.subplots(figsize=(7, 4))\n"
             "ax.plot(dev.examined_fraction * 100, dev.recall10 * 100, 'o-', color='#153d59')\n"
             "for row in dev.itertuples():\n    ax.annotate(f'p={row.probes}', "
             "(row.examined_fraction * 100, row.recall10 * 100), xytext=(0,-16), ha='center', textcoords='offset points')\n"
             "ax.axhline(98, linestyle='--', color='#ae5924', label='Development recall target')\n"
             "ax.set(xlabel='Eligible players scored (%)', ylabel='Exact top-10 neighbours recovered (%)', "
             "title='Choosing how many of 32 clusters to search: 2022 only', ylim=(45,106), xlim=(0,108))\n"
             "ax.legend(); fig.tight_layout()\nfig.savefig(RESULTS / 'cluster_search_tradeoff.png', dpi=180)\nplt.show()"),
        md("## 6. Fair financial comparison\n\n"
           "All four rankers share the same 50-player LSH pool. Integer optimisation matches the individual-similarity "
           "reference's price-bin counts and never exceeds its total starting value. These are lists of alternatives, "
           "not realised purchases. Ridge is the outside method: squared-error fitting with an L2 coefficient penalty. "
           "The player-cluster bootstrap preserves repeated-player dependence. Its intervals condition on fitted "
           "models and observed labels; missing outcomes and correlated season shocks remain limitations."),
        code("display(pd.read_csv(RESULTS / 'ranking_summary.csv').round(4))\n"
             "display(pd.read_csv(RESULTS / 'ranking_intervals.csv').round(4))"),
        md("## 6b. Supervised learning: what is being predicted?\n\n"
           "**Label:** y = log(1 + next-year value) − log(1 + current value). "
           "**Features:** age, age squared, log current value, log minutes, league and role; the extended model adds "
           "target similarity. **Training:** only earlier seasons with already observable outcomes. "
           "Ridge minimises weighted squared errors plus 20 times the squared coefficient norm. This penalty "
           "shrinks unstable estimates. Imputation, scaling and category encoding are fitted inside the training pipeline.\n\n"
           "Below, we fit an actual model for the 2023 snapshot. Future labels are used only to score its predictions. "
           "Repeated candidate/target rows receive weights summing to one per player-season. "
           "The formal diagnostic compares both ridge models with zero change and an earlier-training mean. "
           "RMSE penalises large mistakes more heavily; MAE is the average absolute error. Both are log-change units, "
           "not euros. Report both, with follow-up coverage."),
        code("from analysis.scouting_pipeline import fit_ranker\n"
             "pairs = pd.read_parquet(RESULTS / 'training_pairs.parquet')\n"
             "decision_season = 2023\n"
             "train = pairs[(pairs.season_start < decision_season) & pairs.y.notna()]\n"
             "test = pairs[pairs.season_start == decision_season]\n"
             "assert (train.decision_date + pd.DateOffset(years=1)).max() <= test.decision_date.min()\n"
             "model = fit_ranker(train, style=True)\n"
             "example = test[['player_id','target_similarity','y']].copy()\n"
             "example['predicted_log_change'] = model.predict(test)\ndisplay(example.head(10))\n"
             "ml_metrics = pd.read_csv(RESULTS / 'prediction_metrics.csv')\n"
             "display(ml_metrics[ml_metrics.season.isin([2023,2024])].round(4))"),
        code("fig, axes = plt.subplots(1, 2, figsize=(10, 4.8))\n"
             "for ax, metric in zip(axes, ['rmse','mae']):\n"
             "    pivot = ml_metrics[ml_metrics.season.isin([2023,2024])].pivot(index='model', columns='season', values=metric)\n"
             "    pivot = pivot.rename(index={'zero_change':'No change', 'training_mean':'Past mean', 'ridge_basics':'Basic ridge', 'ridge_similarity':'Ridge + similarity'})\n"
             "    pivot.plot.barh(ax=ax, color=['#153d59','#bd6e35'])\n"
             "    ax.set(title=metric.upper() + ' (lower is better)', xlabel='Log-value-change error', ylabel='')\n"
             "    ax.legend(title='Season', loc='upper center', bbox_to_anchor=(.5,-.18), ncol=2, frameon=False)\n"
             "fig.tight_layout(); fig.savefig(RESULTS / 'prediction_errors.png', dpi=180); plt.show()"),
        md("**Interpretation:** inspect both error measures before claiming improvement. Lower RMSE alone does not "
           "mean better typical predictions or a profitable shortlist. The financial experiment above keeps the "
           "original LSH pools for all rankers; switching to k-means changes the candidate pool and would require "
           "a separate financial comparison. Coefficients in results/scouting/ridge_coefficients.csv describe "
           "conditional associations, not causal effects. Numerical features are standardised; category effects "
           "depend on the encoded reference structure."),
        md("## 7. Worked example and live historical query\n\n"
           "The report case was fixed by the highest-valued striker in season 2023/24, not by attractive future returns. "
           "The query below uses only information available at its July 2024 cutoff. Reranking in the interactive finder "
           "respects the per-player value ceiling; the report additionally matches total spending."),
        code("display(pd.read_csv(RESULTS / 'case_study.csv')[['strategy','target_name','player_name','value','value_next','target_similarity']])\n"
             "display(pd.read_csv(RESULTS / 'case_profiles.csv'))\n"
             "from analysis.find_alternatives import find\n"
             "from threadpoolctl import threadpool_limits\n"
             "with threadpool_limits(limits=2):\n"
             "    alternatives, metadata = find('K. Mbappé', season=2023, limit=5)\n"
             "print(metadata)\ndisplay(alternatives.round(3))\n"
             "with threadpool_limits(limits=2):\n"
             "    clustered, cluster_metadata = find('K. Mbappé', season=2023, limit=5, search='kmeans')\n"
             "print(cluster_metadata)\ndisplay(clustered.round(3))"),
        md("## 8. Source code\n\n"
           "The following executed listings embed the implementation in the notebook appendix. Editable source "
           "files are supplied alongside it. The LSH, k-means, Davies–Bouldin, representation and dated valuation lookup are our implementation; "
           "ridge, preprocessing and mixed-integer optimisation use scikit-learn and SciPy."),
        code("for name in ['panna/scouting.py', 'panna/cluster_search.py', 'panna/valuation_history.py', 'analysis/scouting_pipeline.py', 'analysis/course_extension.py', "
             "'analysis/find_alternatives.py', 'tests/test_scouting.py']:\n"
             "    print('SOURCE:', name)\n    display(Code(filename=str(ROOT / name), language='python'))"),
        md("## 9. Interpretation and contribution statement\n\n"
           "The strongest result is retrieval stability and neighbour fidelity. Small position-filtered searches can "
           "be faster with exact search. Matched-spending financial estimates have intervals containing zero: do not "
           "claim profitable recruitment or equal player ability. The case study cannot substitute for aggregate evaluation.\n\n"
           "**Complete with actual contributions before submission:**\n\n"
           "| Group member | Actual contribution |\n|---|---|\n"
           "| [Name 1] | [To be supplied by the group] |\n"
           "| [Name 2] | [To be supplied by the group] |\n"
           "| [Name 3] | [To be supplied by the group] |\n"
           "| [Name 4] | [To be supplied by the group] |\n"
           "| [Optional fifth member] | [Remove if the group has four members] |\n\n"
           "Sources: [pannadata](https://github.com/peteowen1/pannadata), "
           "[Transfermarkt export](https://github.com/dcaribou/transfermarkt-datasets), supplied Week 4 and Week 6 course slides "
           "(Week 6: slide 26 Davies–Bouldin; slides 29–34 k-means), "
           "[Ridge documentation](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.Ridge.html).")
    ]
    cells[-2].metadata['jupyter']={'outputs_hidden':True}
    nb=nbformat.v4.new_notebook(cells=cells,metadata={'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'}})
    nbformat.write(nb,ROOT/'scouting_appendix.ipynb')
    print('Notebook created:',ROOT/'scouting_appendix.ipynb')


if __name__=='__main__':build()
