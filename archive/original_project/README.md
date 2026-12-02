# Helping smaller clubs recruit affordable central midfielders

**Main question:** Can a smaller club shortlist affordable players suited to its central-midfield role profile
and identify stronger subsequent role activity than equally affordable alternatives?

The main project now uses a club, a historical decision date and a hypothetical EUR 3m player-value ceiling.
It combines two course topics (k-means clustering with Davies-Bouldin evaluation, and hybrid LSH retrieval)
with independently studied ridge regression. AGF in Denmark is the user-selected worked example.
The earlier individual-player similarity project remains available as supporting research history.

## Open these files

- **[Main notebook: club_recruitment_appendix.ipynb](club_recruitment_appendix.ipynb)** — the executed notebook for the final project.
- [Complete file and folder guide](REPOSITORY_GUIDE.html) — searchable explanations of every file, with submission labels.
- [Exact submission checklist](SUBMISSION_FILES.txt) — which supporting files to include with the report and notebook.
- [Four-page report draft](submission/club_recruitment_report_draft.pdf).
- [AGF shortlist CSV](submission/agf_shortlist.csv), containing pre-decision evidence only.
- [Recorded design and limitations](club_recruitment_protocol.json).
- [Results](results/club_recruitment/).
- [Input provenance and checksums](data/scouting/manifest.json).

Authors and real contribution statements still need completing. The supplied brief gives December 4 at the
beginning and December 6 elsewhere; confirm the official deadline and plan for the earlier date.

## Project layout (full workspace)

The active study, compact inputs and submission files are available directly in this folder; no ZIP is needed to run them.
Normal run commands do not create ZIPs. The packaging helpers are optional and can recreate a bundle if requested.

| Location | Contents |
|---|---|
| club_recruitment_appendix.ipynb | Current executed project notebook |
| analysis/ | Current study, artifact builders and supporting earlier analyses |
| panna/ | Shared algorithms and data-processing helpers |
| tests/ | Automated checks |
| data/scouting/ | Compact, reproducible inputs used by the current study |
| data/downloads/ | Original Transfermarkt download kits and their exports; not needed to run the notebook |
| results/club_recruitment/ | Current study outputs |
| submission/ | AGF shortlist and report; supporting earlier report files |
| archive/ | Historical work, preserved older file versions and cleanup records |

The original download launchers are now data/downloads/transfermarkt_kit/download.command and
data/downloads/transfermarkt_kit_2/download.command. Both kits and their downloaded data were preserved.
Standalone ZIP bundles have been removed after checking their contents. Unique older versions are preserved in
archive/unpacked_bundles/; archive/zip_removal_2026-12-01.json records where each file is kept.
Runnable source and configuration paths remain in place because the current study shares some earlier helpers.
See archive/cleanup_2026-12-01.json for the earlier move record.

## What the system does

1. Build a minutes-weighted profile of a club's incumbent central midfielders.
2. Fit playing-style clusters and retain candidates belonging to clusters represented among those incumbents.
   Cluster count is chosen using Davies-Bouldin on 2021 alone, then fixed for later years. Groups are described
   through their measured features; they are not established tactical archetypes.
3. Apply age 21-28, positive observed value up to EUR 3m, and current-club exclusion. Hybrid LSH retrieves up to
   50 candidates; exact cosine/weighted-Jaccard scores rerank those candidates. An exhaustive comparison audits recall.
4. Predict next-season role activity with ridge regression. Separately estimate market value from earlier
   performance profiles without using the candidate's current price as a predictor.
5. Present price, role fit, current activity, predicted activity and valuation discrepancy separately.
   Mark non-dominated alternatives: no other candidate is simultaneously cheaper, at least as similar and
   predicted to be at least as active, with a strict advantage in one dimension.

The role-activity index averages four league-season CM percentiles: progressive passes, progressive carries,
recoveries and interceptions per 90. It measures the specified role's activity, not total player quality,
contribution to wins or equal ability across leagues. At least 20 reference CMs are required.
Future profiles are compared with future CM peers even if the player changes position; stable-CM results
are reported separately.

## Historical test and interpretation

Development uses season_start 2021. Evaluation uses 2022 and 2023, observed at July 2023 and July 2024 decisions,
with following-season sporting profiles. Season 2024 recommendations have no sporting follow-up in this snapshot.
These years were explored earlier: this is chronological exploratory evaluation, not a pristine holdout.

The aggregate cohort is the lower half of eligible clubs within each league by median positive observed player
value. Clubs need at least ten reliable profiles, 70% positive-value coverage and two CMs; at least four eligible
clubs are needed per league. This proxy describes the sampled squad, not a club's actual finances.
AGF is a user-selected example and is shown separately if it does not meet the strict aggregate-cohort rule.

Five ranking rules use the same retrieved pool: previous activity, similarity, cheapest, predicted activity
and valuation discrepancy. Every alternative matches the previous-activity shortlist's price-band counts and
never exceeds its total starting value. These are five alternatives for one role, not a purchase of all five.
The price-bin constraints reuse the original project's tested mixed-integer selection method.

Key readout: the sporting ridge improves prediction error versus carrying current activity forward, but the
matched shortlist advantage over previous-activity ranking is small and its player-bootstrap interval includes zero.
Coverage and missing-outcome bounds accompany all mean activity results. A player without a reliable following-season
profile is unknown, not assigned actual zero minutes or failure. Each profile requires at least 900 event minutes,
so this missingness is selective. Bootstrap intervals condition on fitted models and observed outcomes; they do not
remove missing-data bias, model uncertainty or shared league/season shocks.

Future performance occurs at each player's actual club. This exercise cannot estimate how a hypothetical signing
would have performed at AGF, and shared pools isolate ranking differences rather than prove that style filtering helps.
Transfermarkt values are estimates, not asking prices or transfer fees; wages, contracts, availability and injuries
are not modelled. A positive valuation discrepancy is a hypothesis worth scouting, not proof of undervaluation.
Displayed prediction ranges use a preceding cohort's 90th-percentile absolute error; they are rough past-error ranges,
not guaranteed individual confidence intervals.

## Reproduce

Use Python 3.11-3.13 with requirements-scouting.txt installed in a virtual environment. From this folder:

    SCOUTING_PYTHON=python3 bash run_club_recruitment.sh

The supplied compact data means no network download or original cache is required.
Alternatively open club_recruitment_appendix.ipynb and Run All. To execute the notebook from a terminal:

    python analysis/execute_club_notebook.py

To regenerate the report after evaluation (ReportLab required):

    python analysis/build_club_report.py

To query AGF using only information available at the historical decision date:

    python analysis/club_recruitment.py --club AGF --season 2023 --cap 3000000 --limit 10
    python analysis/club_recruitment.py --club AGF --season 2023 --output agf_candidates.csv

Use an exact club name present in the snapshot. Season 2023 means 1 July 2024.
The query displays no future outcomes and never silently falls back to exhaustive retrieval.
Rerunning report/notebook builders replaces their generated artifacts; notebook authoring clears saved outputs,
so execute it again before packaging.

## Main files

| File | Purpose |
|---|---|
| analysis/club_recruitment.py | Cohorts, club profiles, temporal models, recommendation and historical evaluation |
| panna/scouting.py | Own hybrid representation, MinHash, cosine LSH and exact reranking |
| panna/cluster_search.py | Own k-means++, Lloyd iterations and Davies-Bouldin |
| tests/test_club_recruitment.py | Club-study chronology and model/input behaviour |
| analysis/scouting_pipeline.py | Reused spending-constraint implementation and earlier supporting pipeline |
| analysis/build_club_notebook.py | Focused notebook authoring |
| analysis/build_club_report.py | Four-page report and character-limit check |
| analysis/package_club_recruitment.py | Portable project ZIP |

Original input snapshot: 54,562 canonical player-seasons for 20,221 players. Source URLs and hashes accompany it.
The previous overview is archived as archive/README_before_club_recruitment_2026-12-01.md.
The earlier scouting_appendix.ipynb, results/scouting and run_scouting.sh remain in the full workspace;
their financial results and retrieval benchmarks are separate from this club-level sporting study.
