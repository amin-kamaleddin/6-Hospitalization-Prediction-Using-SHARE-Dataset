"""Build the two private cohorts using SHARE release 9.0.0 Stata archives."""
import argparse
import gc
import os
from pathlib import Path
import shutil
import sys
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parent
MODULES = ("br", "gv_health", "gv_imputations", "hc", "ph", "ac", "gs",
           "ex", "co", "sp", "ep", "dn", "ch", "ho", "ft", "cv_r")


def archive_name(wave):
    return f"sharew{wave}_rel9-0-0_ALL_datasets_stata.zip"


def private_path(value):
    """Reject repository paths even when passed through a symlink."""
    path = Path(value).expanduser().resolve()
    if path.is_relative_to(ROOT) or any((folder / ".git").exists()
                                          for folder in (path, *path.parents)):
        raise ValueError("Keep data and output outside Git repositories.")
    return path


def stage(data, cache):
    data, cache = private_path(data), private_path(cache)
    if cache.is_relative_to(data) or data.is_relative_to(cache):
        raise ValueError("Use separate input and cache directories.")
    if cache.exists() and any(cache.iterdir()):
        raise ValueError("Start with an empty cache that you control.")
    raw, processed = cache / "raw", cache / "processed"
    for folder in (raw, processed):
        folder.mkdir(mode=0o700, parents=True)
    for wave in (5, 6, 7):
        archive = private_path(data / archive_name(wave))
        with ZipFile(archive) as z:
            for module in (MODULES if wave != 7 else ("hc", "cv_r")):
                filename = f"sharew{wave}_rel9-0-0_{module}.dta"
                if filename not in z.namelist():
                    raise ValueError(f"Missing {filename} in {archive.name}.")
                with z.open(filename) as source, (raw / filename).open("xb") as target:
                    shutil.copyfileobj(source, target)
    os.environ["SHARE_DATA_DIR"] = str(raw)
    sys.path.insert(0, str(ROOT / "src"))
    from share_hosp.cohorts import build_cohort
    for wave in (5, 6):
        cohort = build_cohort(wave, wave + 1, True)
        path = processed / f"w{wave}_shared.pkl"
        temporary = path.with_suffix(".temp")
        cohort.to_pickle(temporary)
        temporary.replace(path)
        print(f"Built cohort for waves {wave} and {wave + 1}.", flush=True)
        del cohort
        gc.collect()


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    stage(**vars(parser.parse_args()))
