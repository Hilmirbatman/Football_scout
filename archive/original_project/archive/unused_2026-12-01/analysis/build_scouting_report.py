"""Build a four-page report draft from frozen evaluation outputs (ReportLab)."""
import json
import re
from pathlib import Path
from xml.sax.saxutils import escape
import pandas as pd
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet,ParagraphStyle
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.platypus import SimpleDocTemplate,Paragraph,Spacer,Table,TableStyle,PageBreak

ROOT=Path(__file__).resolve().parents[1]
R=ROOT/'results/scouting'
OUT=ROOT/'submission'
BLUE=colors.HexColor('#153d59')
LIGHT=colors.HexColor('#edf3f6')
styles=getSampleStyleSheet()
styles.add(ParagraphStyle(name='TitleReport',fontName='Helvetica-Bold',fontSize=22,leading=26,textColor=BLUE,spaceAfter=12))
styles.add(ParagraphStyle(name='SectionReport',fontName='Helvetica-Bold',fontSize=12,leading=15,textColor=BLUE,spaceBefore=12,spaceAfter=7))
styles.add(ParagraphStyle(name='BodyReport',fontName='Helvetica',fontSize=10.4,leading=14.5,spaceAfter=9))
styles.add(ParagraphStyle(name='SmallReport',fontName='Helvetica',fontSize=8.5,leading=11,spaceAfter=7))
styles.add(ParagraphStyle(name='CellReport',fontName='Helvetica',fontSize=9,leading=12))


def build():
    OUT.mkdir(exist_ok=True)
    stability=pd.read_csv(R/'stability_summary.csv')
    rankings=pd.read_csv(R/'ranking_summary.csv')
    intervals=pd.read_csv(R/'ranking_intervals.csv')
    retrieval=pd.read_csv(R/'retrieval_queries.csv')
    scaling=pd.read_csv(R/'scaling_queries.csv')
    targetret=pd.read_csv(R/'target_retrieval.csv')
    cluster=pd.read_csv(R/'cluster_retrieval_queries.csv')
    cluster=cluster[cluster.season.isin([2023,2024])]
    selection=json.loads((R/'cluster_selection.json').read_text())
    quality=pd.read_csv(R/'cluster_quality.csv')
    cluster_targets=pd.read_csv(R/'cluster_target_retrieval.csv')
    prediction=pd.read_csv(R/'prediction_metrics.csv')
    cases=pd.read_csv(R/'case_study.csv')
    manifest=json.loads((ROOT/'data/scouting/manifest.json').read_text())
    story=[];plain=[]
    def para(text,style='BodyReport'):
        plain.append(text)
        story.append(Paragraph(escape(text),styles[style]))
    def heading(text):para(text,'SectionReport')
    def table(headers,rows,widths):
        raw=[headers]+rows
        plain.extend(' | '.join(str(v) for v in row) for row in raw)
        data=[[Paragraph(escape(str(v)),styles['CellReport']) for v in row] for row in raw]
        t=Table(data,colWidths=widths,repeatRows=1,hAlign='LEFT')
        t.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),LIGHT),('LINEBELOW',(0,0),(-1,0),.7,BLUE),
                               ('LINEBELOW',(0,-1),(-1,-1),.4,colors.lightgrey),('VALIGN',(0,0),(-1,-1),'TOP'),
                               ('TOPPADDING',(0,0),(-1,-1),7),('BOTTOMPADDING',(0,0),(-1,-1),7)]))
        story.extend([t,Spacer(1,10)])
    def page():story.append(PageBreak())
    para('Affordable stylistic alternatives in football','TitleReport')
    para('DTU 02807 Computational Tools for Data Science | Report draft | 1 December 2026','SmallReport')
    para('Authors: [group member names to be supplied]. Contribution statement: notebook appendix.','SmallReport')
    heading('Question and contribution')
    para('Can event-based similarity search identify affordable alternatives to expensive footballers? A useful shortlist must preserve a target’s playing style without assuming that similar players have equal ability. We build one pipeline: an individual target enters a hybrid LSH index, candidates are filtered by role, age and value, exact similarity reranks the candidates, and an optional value-growth model reorders the shortlist.')
    para('The main contribution is an implemented and evaluated retrieval system. We test whether its profiles remain recognisable across seasons and clubs, how much neighbour accuracy LSH preserves, and whether financial reranking helps under comparable spending. Retrieval is reliable relative to the chosen metric; the financial advantage remains uncertain. Similarity does not establish interchangeable ability.')
    heading('Data and preprocessing')
    para(f'The reproducible snapshot contains {manifest["rows"]:,} player-seasons for {manifest["players"]:,} players, derived from pannadata event profiles [1] and linked to dated Transfermarkt valuations [2]. It covers season starts 2016–2024, excluding 2019. The underlying project stages events and lineups across 37 usable leagues; raw acquisition and cleaning precede this focused experiment.')
    para('Profiles require at least 900 usable event minutes. Events supply per-90 action counts, ratios and action-by-pitch-zone frequencies. The original build rejects unusable match data and invalid coordinates, standardises pitch orientation and retains genuine missing measurements. For this experiment, one main spell per player-season is retained, choosing the largest event-minute spell if multiple rows remain.')
    para('The decision date is 1 July following the season start year. Calendar-year seasons therefore use the following July too. The COVID-delayed 2019 season is excluded because some full-season events occurred after that decision date. Valuations use the last observed record on or before a cutoff, less than 365 days old; stale or unlinked values remain missing.')
    para('Follow-up values are retrieved directly from valuation history, independent of next-season event coverage. In the earlier backtest this recovers 3,707 outcomes, raising coverage from 62.6% to 94.8%; the old similarity shortlist’s median growth falls from 25% to 12.5%. This motivates complete follow-up rather than evaluating only players who remain in the event sample.')
    heading('A focused use of the course')
    para('Two course topics address the same search problem: similar items / LSH [3] and general clustering [5]. We implement both hash-based and k-means candidate retrieval, with exact hybrid reranking. Ridge regression is the independently studied supervised-learning method. Clustering is evaluated as a search alternative, not a claim that its groups are natural football roles.')
    page()
    heading('Representation and search')
    para('Continuous summaries are standardised using the reference season, missing values filled with its mean, and vectors unit-normalised. Action-zone frequencies become rounded counts per 900 minutes, capped at 50. Replicating each token by its count makes set Jaccard equal to weighted Jaccard: sum of minima divided by sum of maxima.')
    para('The score is fixed at 0.5 cosine + 0.5 weighted Jaccard. Hyperplane LSH uses 24 bands of 10 bits; MinHash uses 24 bands of four hashes. A match in either family proposes a candidate, then the exact hybrid score reranks it. Prefix minima compute multiset MinHash without materialising expanded sets. For MinHash, the candidate probability is 1 - (1 - J^r)^b; analogous banding uses bit agreement for cosine [3].')
    heading('Does a profile travel with its player?')
    para('Earlier profiles query next-season players in the same role; earlier data fix scaling. Evaluation requires reliable profiles and an unchanged role in both seasons. “Moved” denotes changed main-club ID. Ties receive average ranks.')
    rows=[]
    for year in [2022,2023]:
        for moved,label in [(False,'Same club'),(True,'Changed club')]:
            d=stability[(stability.from_season==year)&(stability.moved==moved)].set_index('method')
            rows.append([f'{year}/{str(year+1)[-2:]} to next',label,int(d.loc['hybrid','n']),
                         f'{100*d.loc["cosine","top5"]:.1f}%',f'{100*d.loc["hybrid","top5"]:.1f}%'])
    table(['Profile seasons','Context','Players','Cosine top-5','Hybrid top-5'],rows,[125,103,63,94,94])
    para('Hybrid profiles improve identification, but club changes roughly halve success. Chance top-five is about 0.3%. Team context and selection into both seasons limit this stability proxy; it is not expert-labelled replacement quality.','SmallReport')
    heading('Accuracy versus computation')
    retrieval['fraction']=retrieval.candidates/retrieval.pool
    para(f'Across 300 same-role queries in the two evaluation seasons, LSH recall@10 is {retrieval.recall10.mean():.2%}, examining {retrieval.fraction.mean():.1%} of eligible rows. Median exact/LSH query times are {retrieval.exact_ms.median():.2f}/{retrieval.lsh_ms.median():.2f} ms: hashing overhead makes small restricted searches slower. Index construction takes about {retrieval.build_seconds.mean():.2f} s per season.')
    largest=scaling[scaling.n.eq(scaling.n.max())]
    para(f'On the 54,562-row archive, LSH takes {largest.lsh_ms.median():.1f} ms versus exact {largest.exact_ms.median():.1f} ms, with {largest.recall10.mean():.1%} recall. This computational test uses 20 queries, excludes the same player’s other seasons and is not a recruitment backtest. The appendix reports all sizes. Timings exclude preprocessing, include query hashing and vary by machine.','SmallReport')
    heading('Second course topic: cluster-based search')
    para(f'Our k-means implementation uses 32 partitions, k-means++ initialisation and the best of three Lloyd runs. It fits only available continuous style vectors. A query probes the nearest centroids and exactly reranks eligible members. On 150 development queries from 2022, the smallest of 1, 2, 4, 8, 16 or 32 probes reaching 98% recall was {selection["probes"]}. That choice is fixed for the same 300 later-season queries used by LSH.')
    rows=[]
    for method,g in cluster.groupby('method'):
        rows.append([method,f'{g.recall10.mean():.2%}',f'{g.examined_fraction.mean():.1%}',f'{g.query_ms.median():.2f}',f'{g.build_seconds.mean():.2f}'])
    table(['Search','Recall@10','Scored','Query ms','Build s'],rows,[109,100,90,90,90])
    para(f'Davies–Bouldin is {quality[quality.season.isin([2023,2024])].davies_bouldin.mean():.2f}, a geometric diagnostic, not replacement quality. Target-pool recall@50 is {cluster_targets.recall50.mean():.1%}; one query returns 48/50 players. This extension follows the original results and is explicitly exploratory. Financial comparisons retain LSH pools.','SmallReport')
    page()
    heading('Individual targets and fair financial evaluation')
    para('For each season and six roles, the three highest-valued players worth at least EUR 20m are targets. Eligible alternatives are aged 21–28 and worth at most EUR 5m. LSH retrieves 50 candidates per target and exact scores order that pool. Every ranking method sees the same pool; expensive targets are never candidates.')
    tr=targetret[targetret.season_start.isin([2023,2024])]
    para(f'The actual target searches retain {tr.recall50.mean():.1%} of exact top-50 candidates in the evaluation seasons. There is no silent exact-search fallback. The exact pass in the evaluation only measures recall; the interactive finder does not require it.')
    para('Five alternatives are selected for each target-window. Individual similarity is the reference. Average-star reranking uses the mean profile of the ten most valuable players in the role. Basic ridge uses age, age squared, log value, log minutes, league and role; a second ridge adds similarity to this individual target.')
    para('Ridge regression [4] minimises weighted squared prediction error plus alpha times the sum of squared coefficients (alpha = 20). It predicts log(1 + next value) minus log(1 + current value). Standardisation, imputation and category encoding are fitted only on earlier data. Repeated player-season records across targets share unit total training weight. Shrinkage limits unstable coefficients; it does not make the prediction causal.')
    para('Integer optimisation gives every method five selections with the reference’s counts in five starting-value bands and total starting value no greater than the reference. This controls both price mix and spending, rather than merely sharing a EUR 5m ceiling. It evaluates a list of alternatives, not an actual five-player purchase.')
    para('Models refit using only previous seasons whose outcome dates are available at the decision date. Development uses season starts 2020–2022; evaluation uses 2023–2024 (selection summers 2024–2025, follow-up summers 2025–2026). These years were explored previously, so this is chronological evaluation, not a pristine holdout. Parameters were frozen for this pipeline before its results were run.')
    labels={'individual_similarity':'Individual similarity','average_star':'Average-star rerank','basics':'Basic ridge','basics_plus_similarity':'Ridge + target similarity'}
    e=rankings[rankings.period.eq('evaluation')].set_index('strategy')
    rows=[]
    for key in labels:
        g=e.loc[key]
        rows.append([labels[key],f'{100*g.coverage:.1f}%',f'{100*g.median_growth:+.1f}%',
                     f'EUR {g.mean_price/1e6:.2f}m',f'{g.mean_similarity:.3f}'])
    table(['Ranking','Observed','Median growth','Mean value','Similarity'],rows,[160,74,85,91,69])
    para('Each row contains 180 selections across 36 target-windows; candidates may recur for several targets. Outcomes are observed market values, not realised sale proceeds. The model-based lists retain lower average similarity: predicted appreciation and stylistic closeness are different objectives.','SmallReport')
    ci=intervals[(intervals.period=='evaluation')&(intervals.a=='basics')&(intervals.b=='individual_similarity')].iloc[0]
    para(f'Basic ridge minus individual similarity has mean-log-growth difference {ci.difference:+.3f}, with paired player-cluster bootstrap 95% interval [{ci.low:+.3f}, {ci.high:+.3f}] (2,000 replicates). The interval includes zero. Adding target similarity also lacks clear evidence of improvement. The fair test supports financial reranking as an option, not a demonstrated advantage.')
    rm=prediction[prediction.season.eq(2024)].set_index('model')
    para(f'As a prediction check, 2024 basic ridge RMSE is {rm.loc["ridge_basics","rmse"]:.3f} versus {rm.loc["zero_change","rmse"]:.3f} for zero change, but MAE is worse ({rm.loc["ridge_basics","mae"]:.3f} versus {rm.loc["zero_change","mae"]:.3f}). The appendix reports both years, observed coverage and a past-mean baseline, weighting each player-season equally. Lower squared error is not proof of profitable ranking.','SmallReport')
    page()
    heading('Worked example: an alternative to K. Mbappe')
    para('The case is fixed as the highest-valued striker target in season 2023/24, selected without looking at outcomes. On 1 July 2024, K. Mbappe’s recorded value is EUR 180m. These are the individual-similarity shortlist’s observed values and scores:')
    case=cases[cases.strategy.eq('individual_similarity')]
    rows=[]
    for _,g in case.iterrows():
        rows.append([g.player_name,g.competition.replace('_',' '),f'{g.value/1e6:.2f}',
                     'Missing' if pd.isna(g.value_next) else f'{g.value_next/1e6:.2f}',f'{g.target_similarity:.3f}'])
    table(['Candidate','League','Value EUR m','Next EUR m','Similarity'],rows,[99,145,85,85,65])
    para('Otele’s profile has 5.11 dribbles and 3.18 shots per 90 versus Mbappe’s 5.96 and 5.00; their average lateral positions are similar. Fuseini has 6.07 dribbles and 4.46 shots per 90, but much lower passing volume (15.13 versus 39.04). These explain aspects of likeness and disagreement. They do not establish equal quality across leagues. Chader’s missing follow-up is displayed rather than discarded.')
    heading('Limitations and conclusion')
    para('Transfermarkt coverage is uneven, particularly in smaller leagues; value estimates are not acquisition costs. Contracts, wages, availability, injuries, physical attributes and league difficulty are not fully represented. A like-for-like search can reproduce team roles rather than transferable individual ability. Main-club change is not a verified transfer label. Age and role restrictions limit generalisation.')
    para('Remaining financial outcomes may be missing non-randomly. The appendix reports a sensitivity assigning every missing value a complete loss. Bootstrap intervals preserve repeated-player dependence but condition on the fitted models and observed data; they do not capture all year/league shocks or model-selection uncertainty. The worked example is illustrative, and its attractive candidates are not the aggregate result.')
    para('The strongest evidence is for a reproducible retrieval method: a hybrid representation improves cross-season identification, including after club changes, and LSH largely preserves its neighbours. Computational gains depend on search size. Under comparable spending, the apparent financial advantage is uncertain. We therefore recommend similarity retrieval with transparent optional financial reranking, followed by human scouting, rather than claiming automatic discovery of profitable replacements.')
    heading('References and reproducibility')
    for ref in [
        '[1] Pete Owen, pannadata public release. https://github.com/peteowen1/pannadata',
        '[2] dcaribou, transfermarkt-datasets. https://github.com/dcaribou/transfermarkt-datasets . Snapshot valuations end 12 June 2026.',
        '[3] DTU 02807, Week 4 / Similar Items course slides (provided with the project). MinHash and cosine LSH banding.',
        '[4] scikit-learn, Ridge documentation. https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.Ridge.html',
        '[5] DTU 02807, Week 6 / Clustering slides, slides 26 and 29–34: Davies–Bouldin and k-means.']:
        para(ref,'SmallReport')
    para('Appendix: scouting_appendix.ipynb, own source modules, tests, frozen protocol, compact inputs and provenance hashes. Run ./run_scouting.sh from the project folder. The report tables are generated from saved evaluation outputs. Author names and actual contribution statements must be completed before submission.','SmallReport')
    content='\n\n'.join(plain)
    count=len(re.sub(r'\s','',content))
    if count>11000:raise ValueError(f'Report exceeds character limit: {count}')
    (OUT/'report_text.txt').write_text(content+'\n')
    (OUT/'report_metadata.json').write_text(json.dumps({'non_whitespace_characters':count,'limit':11000,'status':'draft: authors and contributions pending'},indent=2)+'\n')
    def footer(canvas,doc):
        canvas.setStrokeColor(colors.lightgrey);canvas.line(42,38,A4[0]-42,38)
        canvas.setFont('Helvetica',8);canvas.setFillColor(BLUE)
        canvas.drawString(42,25,'DTU 02807 | Affordable stylistic alternatives | Draft')
        canvas.drawRightString(A4[0]-42,25,str(doc.page))
    doc=SimpleDocTemplate(str(OUT/'scouting_report_draft.pdf'),pagesize=A4,leftMargin=42,rightMargin=42,topMargin=36,bottomMargin=48)
    doc.build(story,onFirstPage=footer,onLaterPages=footer)
    print('Report characters excluding whitespace:',count)


if __name__=='__main__':build()
