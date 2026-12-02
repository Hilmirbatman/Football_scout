"""Package only the self-contained focused submission, not the raw project cache."""
from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parents[1]
FILES = [
    'README.md', 'requirements-scouting.txt', 'run_scouting.sh',
    'scouting_appendix.ipynb', 'scouting_protocol.json', 'course_extension_protocol.json',
    'panna/__init__.py', 'panna/scouting.py', 'panna/cluster_search.py', 'panna/valuation_history.py',
    'analysis/scouting_pipeline.py', 'analysis/course_extension.py', 'analysis/find_alternatives.py',
    'analysis/build_scouting_notebook.py', 'analysis/execute_scouting_notebook.py',
    'analysis/build_scouting_report.py', 'analysis/package_scouting.py',
    'tests/test_scouting.py', 'submission/scouting_report_draft.pdf',
    'submission/report_metadata.json', 'submission/report_text.txt', 'submission/verification.json',
    'archive/README_before_focus_2026-12-01.md', 'archive/README_candidates_2026-12-01.md',
    'archive/README_full_history.md',
]


def build():
    paths = [ROOT / f for f in FILES]
    for folder in ['data/scouting', 'results/scouting']:
        paths.extend(p for p in (ROOT / folder).iterdir() if p.is_file() and not p.name.startswith('.'))
    destination = ROOT / 'submission/scouting_project_draft.zip'
    with zipfile.ZipFile(destination, 'w', compression=zipfile.ZIP_DEFLATED) as z:
        for path in sorted(set(paths)):
            z.write(path, 'football_scouting/' + str(path.relative_to(ROOT)))
        z.writestr('football_scouting/BUNDLE_NOTE.txt',
                   'Self-contained focused project: compact derived data, executed notebook, source and report.\n'
                   'Run run_scouting.sh or Run All in scouting_appendix.ipynb.\n'
                   'Legacy acquisition and exploratory analyses referenced by archive READMEs are not included.\n'
                   'Authors and actual contribution statements still need completion.\n')
    with zipfile.ZipFile(destination) as z:
        assert z.testzip() is None
        assert len(z.namelist()) == len(set(z.namelist()))
        print(f'{destination}: {len(z.namelist())} files, {destination.stat().st_size/1e6:.1f} MB')


if __name__ == '__main__':
    build()
