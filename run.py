"""Regenerate the hospitalization analysis locally. No data are downloaded."""
import argparse
import os
from pathlib import Path
import subprocess
import sys

from stage_private import ROOT, archive_name, private_path


def plan(data, work, *, screen=True, countries=False, plots=True, font_dir=None):
    """Define the dependency order without opening data or importing model libraries."""
    cache, out = work / "cache", work / "results"
    yield ["stage_private.py", "--data", data, "--cache", cache]
    options = ["--cache", cache, "--out", out]
    for script in ("country_households.py", "analysis.py", "harmonization.py", "dates.py"):
        yield [script, *options]
    yield ["checks.py", *options, "--data", data, *(["--screen"] if screen else [])]
    yield ["table_2.py", "--src", out, "--dest", out / "tables"]
    if plots:
        yield ["figures.py", "--src", out, "--dest", out / "figures",
               *(["--font-dir", font_dir] if font_dir else [])]
    if countries:
        yield ["country_comparison.py", "--cache", cache, "--reference",
               out / "performance.csv", "--out", out / "country_comparison"]


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, required=True, help="Directory of the three licensed ZIPs")
    cli.add_argument("--work", type=Path, required=True, help="New private directory outside Git")
    cli.add_argument("--skip-search", action="store_true", help="Skip only the exploratory model search")
    cli.add_argument("--country-comparison", action="store_true", help="Also compare models within countries")
    cli.add_argument("--skip-figures", action="store_true", help="Omit plots if Arial is unavailable")
    cli.add_argument("--font-dir", type=Path, help="Local directory with Arial Regular and Bold")
    opt = cli.parse_args()
    if sys.version_info[:2] != (3, 12):
        cli.error("Use Python 3.12 with the pinned requirements.")
    if not __debug__:
        cli.error("Run with assertions enabled.")
    os.umask(0o077)
    data, work = private_path(opt.data), private_path(opt.work)
    if work.is_relative_to(data) or data.is_relative_to(work):
        cli.error("Use separate, non-nested locations for inputs and generated files.")
    if work.exists() and (not work.is_dir() or any(work.iterdir())):
        cli.error("Choose an empty work directory for this run.")
    for wave in (5, 6, 7):
        path = private_path(data / archive_name(wave))
        if not path.is_file():
            cli.error(f"Missing {path.name} in the input directory.")
    fonts = opt.font_dir.expanduser().resolve() if opt.font_dir else None
    work.mkdir(mode=0o700, parents=True, exist_ok=True)
    env = dict(os.environ, PYTHONPATH=str(ROOT / "src"), PYTHONDONTWRITEBYTECODE="1",
               OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
               VECLIB_MAXIMUM_THREADS="1", MPLCONFIGDIR=str(work / "matplotlib"))
    env.pop("PYTHONOPTIMIZE", None)
    for script, *args in plan(data, work, screen=not opt.skip_search,
                              countries=opt.country_comparison, plots=not opt.skip_figures,
                              font_dir=fonts):
        print(f"Running {script}", flush=True)
        subprocess.run([sys.executable, ROOT / script, *args], cwd=work, env=env, check=True)
    print("Complete. Keep the cache and results directory private.")


if __name__ == "__main__":
    main()
