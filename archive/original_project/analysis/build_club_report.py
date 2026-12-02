"""Build the four-page club-recruitment report from saved experiment outputs."""
import importlib.util
import json
import re
from pathlib import Path
from xml.sax.saxutils import escape
import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak

ROOT=Path(__file__).resolve().parents[1]
R=ROOT/'results/club_recruitment'
OUT=ROOT/'submission'
BLUE=colors.HexColor('#153d59')
LIGHT=colors.HexColor('#edf3f6')
LABELS={'previous_activity':'Previous activity','similarity':'Similarity','cheapest':'Cheapest',
        'predicted_activity':'Predicted activity','valuation_gap':'Valuation gap'}


def build():
    OUT.mkdir(exist_ok=True)
    spec=importlib.util.find_spec('matplotlib')
    candidates=[]
    if spec and spec.origin:candidates.append(Path(spec.origin).parent/'mpl-data/fonts/ttf')
    candidates += list(Path('/opt/anaconda3/lib').glob('python*/site-packages/matplotlib/mpl-data/fonts/ttf'))
    font_dir=next((p for p in candidates if (p/'DejaVuSans.ttf').exists()),None)
    regular,bold='Helvetica','Helvetica-Bold'
    if font_dir:
        pdfmetrics.registerFont(TTFont('ClubRegular',str(font_dir/'DejaVuSans.ttf')))
        pdfmetrics.registerFont(TTFont('ClubBold',str(font_dir/'DejaVuSans-Bold.ttf')))
        regular,bold='ClubRegular','ClubBold'
    styles=getSampleStyleSheet()
    styles.add(ParagraphStyle(name='ClubTitle',fontName=bold,fontSize=22,leading=26,textColor=BLUE,spaceAfter=12))
    styles.add(ParagraphStyle(name='ClubSection',fontName=bold,fontSize=12,leading=15,textColor=BLUE,spaceBefore=10,spaceAfter=7))
    styles.add(ParagraphStyle(name='ClubBody',fontName=regular,fontSize=9.8,leading=13.7,spaceAfter=8))
    styles.add(ParagraphStyle(name='ClubSmall',fontName=regular,fontSize=8.1,leading=10.6,spaceAfter=7))
    styles.add(ParagraphStyle(name='ClubCell',fontName=regular,fontSize=8.5,leading=11.2))
    cfg=json.loads((ROOT/'club_recruitment_protocol.json').read_text())
    manifest=json.loads((ROOT/'data/scouting/manifest.json').read_text())
    choice=json.loads((R/'cluster_choice.json').read_text())
    case=json.loads((R/'case_metadata.json').read_text())
    rankings=pd.read_csv(R/'ranking_summary.csv')
    intervals=pd.read_csv(R/'ranking_intervals.csv')
    retrieval=pd.read_csv(R/'retrieval_audit.csv')
    clusterq=pd.read_csv(R/'cluster_quality.csv')
    development=pd.read_csv(R/'cluster_development.csv')
    predictions=pd.read_csv(R/'prediction_metrics.csv')
    candidates=pd.read_csv(R/'case_candidates.csv')
    incumbents=pd.read_csv(R/'case_incumbents.csv')
    e=rankings[rankings.period.eq('evaluation')].set_index('strategy')
    ret=retrieval[retrieval.season.isin(cfg['evaluation_seasons'])].copy()
    ci=intervals[(intervals.period=='evaluation')&(intervals.strategy=='predicted_activity')].iloc[0]
    story=[];plain=[]
    def para(text,style='ClubBody'):
        plain.append(text);story.append(Paragraph(escape(text),styles[style]))
    def heading(text):para(text,'ClubSection')
    def table(headers,rows,widths):
        raw=[headers]+rows
        plain.extend(' | '.join(str(v) for v in row) for row in raw)
        t=Table([[Paragraph(escape(str(v)),styles['ClubCell']) for v in row] for row in raw],colWidths=widths,repeatRows=1,hAlign='LEFT')
        t.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),LIGHT),('LINEBELOW',(0,0),(-1,0),.7,BLUE),
                              ('LINEBELOW',(0,-1),(-1,-1),.4,colors.lightgrey),('VALIGN',(0,0),(-1,-1),'TOP'),
                              ('TOPPADDING',(0,0),(-1,-1),6),('BOTTOMPADDING',(0,0),(-1,-1),6)]))
        story.extend([t,Spacer(1,8)])
    def page():story.append(PageBreak())

    para('Affordable recruitment for a club\'s midfield','ClubTitle')
    para('DTU 02807 Computational Tools for Data Science | Draft | 1 December 2026','ClubSmall')
    para('Authors: [names to be supplied]. Actual contributions: notebook appendix.','ClubSmall')
    heading('Question and practical contribution')
    para('Can a smaller club shortlist affordable central midfielders suited to its incumbent role profile and identify stronger subsequent role activity than equally affordable alternatives? The motivation is to help clubs with limited resources make informed scouting decisions. We implement a club-specific search, separate stylistic fit from an activity forecast, and flag potential valuation discrepancies for further investigation.')
    para('The system combines two course topics: k-means clustering with Davies-Bouldin evaluation [3], and locality-sensitive hashing (LSH) for similar-item retrieval [4]. Ridge regression [5] is the independently studied supervised-learning method. All methods serve one recruitment decision: finding candidates for ball progression and ball recovery in central midfield.')
    heading('Data, decision date and role outcome')
    para(f'The compact snapshot contains {manifest["rows"]:,} player-seasons for {manifest["players"]:,} players, derived from pannadata event profiles [1] and linked to dated Transfermarkt valuations [2]. It covers season starts 2016-2024 except 2019. Profiles require at least 900 event minutes; one main club spell is kept per player-season. This selects players with substantial observed participation.')
    para('A decision uses profiles available by 1 July following the season start. The delayed 2019 season is excluded; calendar-year leagues also use the following July. Current market value is the latest record on or before that date and less than 365 days old. These estimates are proxies for affordability, not asking prices, actual transfer fees or total employment costs.')
    para('The bounded role-activity index averages four equally weighted percentiles: progressive passes, progressive carries, recoveries and interceptions per 90. References are central midfielders in the same league and season, with at least 20 reference players. Next-season activity uses next-season references, including when a candidate changes position; a same-CM sensitivity is also reported.')
    para('The index captures relative activity in a specified role. It does not measure total player quality, possession-adjusted contribution or wins. League-relative percentiles are not a league-strength adjustment. Missing metrics or an absent reliable next-season profile leave the outcome unknown; they do not imply zero minutes or failure.')
    heading('A transparent smaller-club scenario')
    para('Eligible clubs have at least ten reliable profiles, at least 70% positive valuation coverage and two central midfielders. Within leagues with four or more such clubs, the bottom half by median observed player value forms the evaluation sample. This is a sampled-squad valuation proxy for a smaller club. Candidates are aged 21-28, valued above zero and at most EUR 3m, and are not current teammates. The ceiling is hypothetical.')

    page()
    heading('Course methods: a club profile becomes a shortlist')
    para('Continuous summaries are standardised within the current CM database, mean-imputed and unit-normalised. Derived activity percentiles are excluded from search features. Action-zone frequencies become rounded counts per 900 minutes, capped at 50. Club targets are minutes-weighted means of incumbent CM vectors and token counts. The vector mean is renormalised. This represents continuity with the existing role profile, not a coach-specified tactical change.')
    para(f'Our k-means implementation uses k-means++ initialisation and Lloyd updates, retaining the best of three runs by inertia. We compare k=2,3,4,5,6 on the 2021 development database and select the lowest Davies-Bouldin value: k={choice["k"]}. That count is frozen for later seasons, whose available profiles refit the clusters. Candidates must belong to a cluster occupied by at least one incumbent CM. Cluster IDs are computational groups; labels are not assumed to be natural tactical roles.')
    table(['Development k','Davies-Bouldin','Within-cluster sum of squares'],
          [[int(g.k),f'{g.davies_bouldin:.3f}',f'{g.inertia:.1f}'] for g in development.itertuples()],[110,150,219])
    para('Hybrid LSH unites random-hyperplane buckets (24 bands, ten bits) and MinHash buckets (24 bands, four hashes). Multiset token replication gives weighted Jaccard; prefix minima avoid expanding the sets. Eligible bucket hits are reranked by 0.5 cosine + 0.5 weighted Jaccard, returning at most 50 candidates. A separate exact pass audits recall; it does not replace missing LSH candidates.')
    para(f'Across {len(ret)} evaluation club-windows, mean recall of the exact eligible top-50 is {ret.recall50.mean():.1%}. LSH scores {(ret.examined/ret.eligible).mean():.1%} of eligible candidates on average. {int(ret.returned.lt(5).sum())} windows return fewer than five candidates. Recall is measured after the cluster gate; it does not establish that the gate preserves every useful player. Small restricted searches may favour exact search computationally.','ClubSmall')
    heading('Outside method: two distinct ridge predictions')
    para('Both ridge models minimise squared training error plus 20 times the squared coefficient norm. Median imputation, standardisation and league encoding fit on earlier data only. Inputs include age and age squared, log minutes, current role activity, progression, recovery, interceptions, pass accuracy, tackle success, dispossessions and key passes.')
    para('The sporting model adds log current value and predicts next-season role activity, clipped to [0,1]. Its training labels must be observable by the decision date. The price model predicts log current market value and excludes current value from its inputs. Predicted log value minus observed log value is a valuation-gap signal; a positive gap flags a model discrepancy, not proven undervaluation.')
    para('Past-cohort absolute prediction errors provide illustrative ranges using their 90th percentile. They are not guaranteed individual confidence intervals under league or time shifts. The club interface keeps price, fit, activity forecasts and ranges separate; it highlights candidates not dominated on price, fit and predicted activity.','ClubSmall')

    page()
    heading('Historical evaluation under comparable spending')
    para('Development uses season start 2021; evaluation uses 2022 and 2023, with sporting follow-up in 2023 and 2024. The 2024 query is available but has no sporting follow-up in this snapshot. Earlier project work explored these seasons, so this is an explicitly exploratory chronological evaluation, not an untouched holdout.')
    para('Each club-window has five lists from one common retrieved pool. Previous activity is the reference. Alternatives rank by similarity, low value, predicted activity or valuation gap. Integer optimisation gives each list the reference price-band counts and no greater sum of starting market values. These are five alternatives for one position, not a proposed five-player purchase.')
    table(['Ranking','Observed','Activity','Missing-outcome bounds','Mean EUR m'],
          [[LABELS[key],f'{e.loc[key,"coverage"]:.1%}',f'{e.loc[key,"observed_activity"]:.3f}',
            f'{e.loc[key,"activity_lower_bound"]:.3f} to {e.loc[key,"activity_upper_bound"]:.3f}',f'{e.loc[key,"mean_price"]/1e6:.2f}']
           for key in LABELS],[127,74,67,133,78])
    para(f'Each method has {int(e.loc["previous_activity","selections"]):,} selections across {int(e.loc["previous_activity","clubs"])} club-windows; candidates recur across clubs. Activity is the observed-outcome mean. Bounds assign every missing bounded activity score 0 or 1. They are sensitivity limits, not confidence intervals. The notebook also reports coverage, actual-club minutes, same-CM sensitivity and market-value follow-up.','ClubSmall')
    para(f'Predicted activity minus previous activity is {ci.difference:+.4f}, with paired player-cluster bootstrap 95% interval [{ci.low:+.4f}, {ci.high:+.4f}] from {int(ci.replicates):,} replicates. The interval contains zero. Resampling players preserves repeated selection dependence but conditions on fitted models and observed labels. Missing outcomes and shared league/year shocks remain unresolved.')
    heading('Prediction accuracy and shortlist value are different tests')
    sport=predictions[predictions.target.eq('next_role_activity')&predictions.season.isin(cfg['evaluation_seasons'])]
    rows=[]
    for year,g in sport.groupby('season'):
        r=g.set_index('model')
        rows.append([int(year),f'{r.loc["ridge","coverage"]:.1%}',f'{r.loc["past_mean","rmse"]:.3f}',
                     f'{r.loc["previous_activity","rmse"]:.3f}',f'{r.loc["ridge","rmse"]:.3f}'])
    table(['Decision season','Observed','Past mean RMSE','Previous RMSE','Ridge RMSE'],rows,[105,79,103,103,89])
    para('Ridge reduces forecast error relative to simple baselines in these later seasons, while its shortlist advantage over previous activity remains uncertain. Similarity and valuation-gap lists have lower observed role activity than the reference. Their different missingness prevents a simple population-wide superiority claim. A model-price gap therefore remains scouting evidence to examine, not a standalone purchasing rule.')

    page()
    heading(f'Worked example: {case["team_name"]}, central midfield')
    para(f'The case uses the {case["decision_date"]} snapshot and a hypothetical EUR {case["value_cap_eur"]/1e6:.0f}m ceiling. It is selected from pre-decision information and user preference, not subsequent player outcomes. The sampled squad has median observed player value EUR {case["median_observed_player_value"]/1e6:.2f}m; this is not the club\'s actual budget. The profile uses {len(incumbents)} incumbent CMs. The search returns {case["returned"]} candidates from {case["eligible"]} eligible players.')
    if not case.get('in_evaluation_cohort',True):
        para('AGF is the user-selected illustration and falls outside the rule-selected lower-half club cohort. Its case does not contribute to the aggregate evaluation results.','ClubSmall')
    shown=candidates.head(5)
    table(['Candidate','Value EUR m','Fit','Activity forecast','Model value EUR m'],
          [[g.player_name,f'{g.value/1e6:.2f}',f'{g.fit:.3f}',f'{g.predicted_activity:.3f}',f'{g.estimated_value/1e6:.2f}']
           for g in shown.itertuples()],[120,90,58,105,106])
    para('These rows follow the interface ordering: candidates on the price/fit/forecast Pareto frontier first, then similarity. A candidate is dominated if another costs no more, fits no worse and has at least as high predicted activity, with one strict improvement. This displays trade-offs without claiming a uniquely correct combined score. Future outcomes do not determine the displayed order.','ClubSmall')
    first=shown.iloc[0]
    para(f'For {first.player_name}, the activity forecast is {first.predicted_activity:.3f}, with illustrative past-error range [{first.predicted_activity_low:.3f}, {first.predicted_activity_high:.3f}]. Its model value is EUR {first.estimated_value/1e6:.2f}m versus recorded EUR {first.value/1e6:.2f}m. The full candidate file provides the valuation range and all four role metrics. Wide ranges or disagreement between fit and activity should prompt closer video and contextual review.')
    heading('What the evidence supports')
    para('The contribution is a reproducible decision-support workflow for a specified role and spending scenario. It retrieves stylistically relevant options, forecasts a transparent activity proxy and exposes price discrepancies. Strong previous activity remains a competitive ranking baseline. The evidence supports informed shortlisting and further scouting, with no established incremental ranking benefit from ridge over that baseline.')
    para('Future performance is observed at each player\'s actual club, not at the hypothetical recruiting club. The experiment cannot show how signing these players would affect AGF or help it win against wealthier teams. Shared candidate pools test ranking differences, not whether style filtering causes successful signings. Wages, availability, contract terms, injuries, off-ball behaviour, league strength and the 900-minute selection threshold limit interpretation.')
    heading('References and reproducibility')
    refs=[
        '[1] Pete Owen, pannadata. https://github.com/peteowen1/pannadata',
        '[2] dcaribou, transfermarkt-datasets. https://github.com/dcaribou/transfermarkt-datasets',
        '[3] DTU 02807, Week 6 slides: k-means and Davies-Bouldin evaluation.',
        '[4] DTU 02807, Week 4 slides: MinHash and cosine LSH banding.',
        '[5] scikit-learn, Ridge. https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.Ridge.html']
    for ref in refs:para(ref,'ClubSmall')
    para('Appendix: club_recruitment_appendix.ipynb. Code: analysis/club_recruitment.py. Protocol: club_recruitment_protocol.json. Compact inputs, provenance hashes, tests and saved outputs are included. Run the notebook from the project folder. Complete author names and actual contribution statements before submission.','ClubSmall')
    text='\n\n'.join(plain)
    count=len(re.sub(r'\s','',text))
    if count>10750:raise ValueError(f'Text leaves insufficient room for footers: {count}')
    def footer(canvas,doc):
        canvas.setStrokeColor(colors.lightgrey);canvas.line(42,38,A4[0]-42,38)
        canvas.setFont(regular,7.5);canvas.setFillColor(BLUE)
        canvas.drawString(42,25,'DTU 02807 | Affordable club recruitment | Draft')
        canvas.drawRightString(A4[0]-42,25,str(doc.page))
    path=OUT/'club_recruitment_report_draft.pdf'
    doc=SimpleDocTemplate(str(path),pagesize=A4,leftMargin=42,rightMargin=42,topMargin=36,bottomMargin=48)
    doc.build(story,onFirstPage=footer,onLaterPages=footer)
    from pypdf import PdfReader
    pdf=PdfReader(path)
    actual=sum(len(re.sub(r'\s','',page.extract_text())) for page in pdf.pages)
    if len(pdf.pages)!=4 or actual>11000:raise ValueError(f'PDF must have 4 pages and <=11000 characters: pages={len(pdf.pages)}, characters={actual}')
    (OUT/'club_report_text.txt').write_text(text+'\n')
    (OUT/'club_report_metadata.json').write_text(json.dumps(dict(source_non_whitespace_characters=count,
        pdf_non_whitespace_characters_including_footers=actual,pages=len(pdf.pages),limit=11000,
        status='draft: authors and actual contributions pending',case=case['team_name']),indent=2)+'\n')
    print('Club report:',len(pdf.pages),'pages;',actual,'non-whitespace characters including footers')


if __name__=='__main__':build()
