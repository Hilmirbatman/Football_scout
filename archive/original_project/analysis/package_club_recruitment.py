"""Build the portable, focused club recruitment project archive."""
from pathlib import Path
import zipfile
ROOT=Path(__file__).resolve().parents[1]
FILES=[
    'README.md','.gitignore','requirements-scouting.txt','run_club_recruitment.sh',
    'club_recruitment_appendix.ipynb','club_recruitment_protocol.json','scouting_protocol.json',
    'panna/__init__.py','panna/scouting.py','panna/cluster_search.py','panna/valuation_history.py',
    'analysis/club_recruitment.py','analysis/scouting_pipeline.py','analysis/build_club_notebook.py',
    'analysis/build_club_report.py','analysis/execute_club_notebook.py','analysis/package_club_recruitment.py',
    'tests/test_scouting.py','tests/test_club_recruitment.py',
    'submission/club_recruitment_report_draft.pdf','submission/club_report_text.txt',
    'submission/club_report_metadata.json','submission/club_verification.json',
    'submission/agf_shortlist.csv',
]


def build():
    paths=[ROOT/f for f in FILES]
    for folder in ['data/scouting','results/club_recruitment']:
        paths.extend(p for p in (ROOT/folder).iterdir() if p.is_file() and not p.name.startswith('.'))
    out=ROOT/'submission/club_recruitment_project.zip'
    with zipfile.ZipFile(out,'w',compression=zipfile.ZIP_DEFLATED) as z:
        for path in sorted(set(paths)):z.write(path,'football_scouting/'+str(path.relative_to(ROOT)))
        z.writestr('football_scouting/BUNDLE_NOTE.txt',
                   'Focused club recruitment study, approved AGF worked example.\n'
                   'Includes compact data, source, executed notebook, results and report draft.\n'
                   'Historical exploratory analyses referenced in README remain in the original workspace.\n'
                   'Authors and actual contributions must be supplied before submission.\n')
    with zipfile.ZipFile(out) as z:
        assert z.testzip() is None
        assert len(z.namelist())==len(set(z.namelist()))
        print(f'{out}: {len(z.namelist())} files, {out.stat().st_size/1e6:.1f} MB')


if __name__=='__main__':build()
