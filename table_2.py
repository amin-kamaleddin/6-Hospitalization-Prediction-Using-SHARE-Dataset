"""Format paired comparisons and country-level calibration from local analysis output."""

import argparse
import csv
from pathlib import Path


GROUPS = {
    "Later": "All countries",
    "Shared": "Represented in development",
    "Additional": "Absent from development",
}
NEW = {"Croatia", "Greece", "Poland", "Portugal"}


def read_rows(path):
    with path.open(newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def format_number(number, digits):
    if abs(number) < 0.5 * 10 ** (-digits):
        number = 0.0
    return f"{number:.{digits}f}".replace("-", "−")


def estimate(row, column, scale=1, digits=2):
    point, low, high = (
        float(row[column + suffix]) * scale for suffix in ("", "_lo", "_hi")
    )
    if scale < 0:
        low, high = high, low
    if not low <= point <= high:
        raise ValueError(f"Check {column} for {row['sample']}")
    value, lower, upper = (format_number(x, digits) for x in (point, low, high))
    return f"{value} ({lower}, {upper})"


def panel_b(source):
    rows = {
        row["sample"]: row for row in read_rows(source / "contrasts.csv")
        if row["first"] == "Expanded" and row["second"] == "Core"
    }
    yield ["Countries", "Gain in discrimination × 1,000",
           "Brier score reduction × 1,000", "Gain in net benefit per 100 respondents"]
    for name, label in GROUPS.items():
        row = rows[name]
        yield [label, estimate(row, "auc", 1000, 1), estimate(row, "brier", -1000),
               estimate(row, "nb20", 100)]


def panel_c(source):
    rows = {
        row["sample"]: row for row in read_rows(source / "performance.csv")
        if row["model"] == "Expanded" and row["sample"] not in GROUPS
        and row["sample"] != "Internal" and int(row["n"]) >= 20
    }
    if not rows or not NEW.issubset(rows) or any(int(r["events"]) > int(r["n"]) for r in rows.values()):
        raise ValueError("Check country coverage and event counts in performance.csv")
    yield ["Model development", "Country", "Respondents", "With a stay",
           "Calibration intercept", "Calibration slope", "Brier score × 1,000"]
    for name in sorted(rows, key=lambda country: (country in NEW, country)):
        row = rows[name]
        status = "Absent" if name in NEW else "Represented"
        yield [status, name, f"{int(row['n']):,}", f"{int(row['events']):,}",
               estimate(row, "calibration_intercept"), estimate(row, "calibration_slope"),
               estimate(row, "brier", 1000, 1)]


def main():
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--src", type=Path, required=True)
    args.add_argument("--dest", type=Path, required=True)
    options = args.parse_args()
    tables = {"Table_2B.csv": list(panel_b(options.src)),
              "Table_2C.csv": list(panel_c(options.src))}
    options.dest.mkdir(exist_ok=True, parents=True)
    for filename, rows in tables.items():
        with (options.dest / filename).open("w", newline="", encoding="utf-8-sig") as handle:
            csv.writer(handle).writerows(rows)


if __name__ == "__main__":
    main()
