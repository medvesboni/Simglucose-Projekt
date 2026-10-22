"""
Writes a data quality report to the console and to data/report_<name>.md.

    python DL/scripts/analyze_data.py                                  the raw folder
    python DL/scripts/analyze_data.py --source DL/data/trainData.csv   the old data, for comparison
"""
import argparse
import warnings
from pathlib import Path

import _bootstrap  # noqa: F401

from DL.config import DATA_DIR, RAW_DIR
from DL.data_pipeline.analysis import build_report
from DL.data_pipeline.loading import load_days


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", type=Path, default=RAW_DIR, help="raw folder or one legacy CSV")
    arguments = parser.parse_args()
    warnings.filterwarnings("ignore")

    days = load_days(arguments.source)
    report_name = arguments.source.name.replace(".csv.gz", "").replace(".csv", "")
    report = build_report(days, report_name)
    print(report)

    report_file = DATA_DIR / f"report_{report_name}.md"
    report_file.write_text(report, encoding="utf-8")
    print(f"\nSaved: {report_file}")


if __name__ == "__main__":
    main()
