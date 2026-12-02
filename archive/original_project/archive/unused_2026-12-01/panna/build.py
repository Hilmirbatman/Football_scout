"""Build the international scouting dataset from the pannadata release.

    python3 -m panna.build --england        # EPL, Championship, League One, League Two (all seasons 2010/11-2026/27)
    python3 -m panna.build --all            # every men's domestic league in the catalog (England first)

Re-running is cheap: downloads are cached (data/pannadata/sources.csv) and each staged competition-season is skipped
if data/pannadata/stage/<comp>/<season>/qc.json exists. Use --force to re-stage.

Outputs (written to $PANNA_CACHE/processed/ and copied into the project's data/pannadata/processed/):
    profiles_<scope>.parquet          one row per player x club x competition x season, seasons 2010/11-2025/26
    profiles_<scope>_partial.parquet  the same for the unfinished 2026 / 2026-27 seasons
    coverage_<scope>.csv              what every league-season contains (see inventory.py)
    xt_grid_england_train.npy         xT grid fitted on English seasons 2019/20-2023/24 only (frozen; used everywhere)
    runtime_<scope>.json              timings and storage
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
import pandas as pd
import pyarrow.compute as pc
import pyarrow.dataset as ds

from panna.download import PROCESSED, RAW, export, fetch, release_assets
from panna.events import STAGE, stage_season
from panna.profiles import catalog, comp_season_profiles, finalize, season_meta
from panna.methods import fit_grid

ENGLAND = ["EPL", "Championship", "League_One", "League_Two"]
XT_TRAIN_SEASONS = ["2019-2020", "2020-2021", "2021-2022", "2022-2023", "2023-2024"]
GRID = os.path.join(PROCESSED, "xt_grid_england_train.npy")
INDEX_FILES = ["opta-catalog.json", "opta-manifest.parquet", "opta_lineups.parquet", "opta_players.parquet"]


def mens_leagues() -> list[str]:
    c = catalog()
    leagues = c[(c.type == "league") & (c.index != "WSL")].index.tolist()
    return ENGLAND + sorted(x for x in leagues if x not in ENGLAND)


def seasons_of(comp: str) -> list[str]:
    """Season labels from 2010 on that the index or the lineups know for this competition."""
    man = pd.read_parquet(fetch("opta-manifest.parquet", quiet=True), columns=["competition", "season"])
    lu = ds.dataset(fetch("opta_lineups.parquet", quiet=True)).to_table(
        filter=pc.field("competition") == comp, columns=["season"]).column("season").unique().to_pylist()
    s = set(man[man.competition == comp].season) | set(lu)
    return sorted(x for x in s if x[:4].isdigit() and int(x[:4]) >= 2010)


def fit_england_grid() -> np.ndarray:
    if os.path.exists(GRID):
        return np.load(GRID)
    parts = []
    for comp in ENGLAND:
        for s in XT_TRAIN_SEASONS:
            p = os.path.join(STAGE, comp, s, "actions.parquet")
            if os.path.exists(p):
                parts.append(pd.read_parquet(p, columns=["kind", "success", "goal", "x0", "y0", "x1", "y1"]))
    A = pd.concat(parts, ignore_index=True)
    grid = fit_grid(A)
    os.makedirs(PROCESSED, exist_ok=True)
    np.save(GRID, grid)
    print(f"  xT grid fitted on {len(A):,} English actions from {XT_TRAIN_SEASONS[0]}..{XT_TRAIN_SEASONS[-1]}: max {grid.max():.3f}")
    return grid


def events_readable(path: str) -> tuple[bool, str]:
    """Some small files in the release were written by a newer Arrow whose statistics pyarrow 19 cannot read; a bad
    read can abort the interpreter, so the test runs in a separate process."""
    import subprocess
    import sys
    code = f"import pyarrow.parquet as pq; pq.read_table({path!r}, columns=['season'])"
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    if r.returncode == 0:
        return True, ""
    import pyarrow.parquet as pq
    try:
        md = pq.ParquetFile(path).metadata
        info = f"{md.num_rows:,} rows, written by {md.created_by}"
    except Exception:
        info = "metadata unreadable"
    return False, f"events file unreadable with this pyarrow ({info})"


def du(path: str) -> int:
    return sum(os.path.getsize(os.path.join(d, f)) for d, _, fs in os.walk(path) for f in fs)


def run(scope: str, comps: list[str], force: bool = False):
    from panna.inventory import coverage_table
    t0 = time.time()
    timings = {}
    for f in INDEX_FILES:
        fetch(f)
    assets = release_assets()
    os.makedirs(PROCESSED, exist_ok=True)

    # 1. stage every competition-season. England first: the frozen xT grid is fitted on its training seasons
    order = [c for c in ENGLAND if c in comps] + [c for c in comps if c not in ENGLAND]
    for comp in order:
        if comp not in ENGLAND and not os.path.exists(GRID):
            for e in ENGLAND:                 # the grid needs the English training seasons staged
                for s in XT_TRAIN_SEASONS:
                    stage_season(e, s, has_events_file=True)
        t = time.time()
        has_file = f"events_{comp}.parquet" in assets
        note = "" if has_file else "no events file in the release"
        if has_file:
            ok, why = events_readable(fetch(f"events_{comp}.parquet"))
            if not ok:
                has_file, note = False, why
                print(f"  {comp}: {why}")
        n = 0
        for s in seasons_of(comp):
            stage_season(comp, s, force=force, has_events_file=has_file, note=note)
            n += 1
        timings[f"stage {comp}"] = round(time.time() - t, 1)
        print(f"  staged {comp}: {n} seasons ({timings[f'stage {comp}']} s)", flush=True)
    grid = fit_england_grid()

    # 2. profiles
    t = time.time()
    parts = []
    for comp in order:
        for s in seasons_of(comp):
            if os.path.exists(os.path.join(STAGE, comp, s, "lineups.parquet")) and season_meta(s)["window"] != "old":
                p = comp_season_profiles(comp, s, grid)
                if len(p):
                    parts.append(p)
        print(f"  profiles {comp} done", flush=True)
    P = finalize(pd.concat(parts, ignore_index=True))
    tok = [c for c in P.columns if c.startswith("tok:")]
    P[tok] = P[tok].astype("float32")
    P[P.window != "partial"].to_parquet(os.path.join(PROCESSED, f"profiles_{scope}.parquet"))
    P[P.window == "partial"].to_parquet(os.path.join(PROCESSED, f"profiles_{scope}_partial.parquet"))
    timings["profiles"] = round(time.time() - t, 1)

    # 3. coverage
    cov = coverage_table(order, P)
    cov.to_csv(os.path.join(PROCESSED, f"coverage_{scope}.csv"), index=False)
    timings["total"] = round(time.time() - t0, 1)
    info = {"scope": scope, "competitions": order, "timings_s": timings,
            "storage_bytes": {"raw": du(RAW), "stage": du(STAGE), "processed": du(PROCESSED)},
            "profiles": int((P.window != "partial").sum()), "partial_profiles": int((P.window == "partial").sum())}
    json.dump(info, open(os.path.join(PROCESSED, f"runtime_{scope}.json"), "w"), indent=1)
    export(*(os.path.join(PROCESSED, f) for f in (f"profiles_{scope}.parquet", f"profiles_{scope}_partial.parquet",
                                                 f"coverage_{scope}.csv", f"runtime_{scope}.json")), GRID)
    print(json.dumps(info, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--england", action="store_true")
    g.add_argument("--all", action="store_true")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    if a.england:
        run("england", ENGLAND, a.force)
    else:
        run("all", mens_leagues(), a.force)
