import os
import csv
from pathlib import Path
from collections import Counter, defaultdict


# ============================================================
# MIT-BIH ANNOTATION ANALYSIS V1
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "datasets" / "mitbih"
OUTPUT_FILE = DATA_DIR / "mitbih_annotation_distribution.csv"
RECORD_SUMMARY_FILE = DATA_DIR / "mitbih_annotation_record_summary.csv"


print("=" * 75)
print("MIT-BIH ANNOTATION ANALYSIS V1")
print("=" * 75)

print()
print(f"Dataset directory:")
print(DATA_DIR)

if not DATA_DIR.exists():
    raise FileNotFoundError(
        f"MIT-BIH dataset directory not found: {DATA_DIR}"
    )


# ============================================================
# FIND ECG RECORDS
# ============================================================

csv_files = sorted(DATA_DIR.glob("*.csv"))

print()
print(f"ECG CSV files found: {len(csv_files)}")

if len(csv_files) == 0:
    raise RuntimeError("No MIT-BIH CSV files found.")


# ============================================================
# GLOBAL COUNTERS
# ============================================================

global_counter = Counter()

record_counter = {}

records_with_annotations = 0
records_without_annotations = 0

total_annotation_lines = 0
valid_annotation_lines = 0
invalid_annotation_lines = 0


# ============================================================
# PROCESS EACH RECORD
# ============================================================

print()
print("=" * 75)
print("PROCESSING ANNOTATIONS")
print("=" * 75)

for index, csv_file in enumerate(csv_files, start=1):

    record_id = csv_file.stem

    annotation_file = DATA_DIR / f"{record_id}annotations.txt"

    record_counter[record_id] = Counter()

    if not annotation_file.exists():
        records_without_annotations += 1

        print(
            f"[{index}/{len(csv_files)}] "
            f"{record_id}: annotation file NOT FOUND"
        )

        continue

    records_with_annotations += 1

    try:

        with open(
            annotation_file,
            "r",
            encoding="utf-8",
            errors="ignore"
        ) as f:

            for line in f:

                total_annotation_lines += 1

                line = line.strip()

                if not line:
                    continue

                # ------------------------------------------------
                # Parse annotation line
                #
                # Expected MIT-BIH text annotation format may vary,
                # therefore we inspect tokens rather than assuming
                # a single fixed column position.
                # ------------------------------------------------

                parts = line.split()

                if len(parts) < 2:
                    invalid_annotation_lines += 1
                    continue

                # Find the annotation symbol.
                #
                # In the exported files, annotation information is
                # commonly represented after sample/time fields.
                #
                # We look for a short symbolic token.
                symbol = None

                for token in parts[1:]:

                    cleaned = token.strip()

                    if len(cleaned) == 1:

                        # Avoid treating ordinary numeric values
                        # as annotation symbols.
                        if not cleaned.isdigit():
                            symbol = cleaned
                            break

                if symbol is None:
                    invalid_annotation_lines += 1
                    continue

                record_counter[record_id][symbol] += 1
                global_counter[symbol] += 1

                valid_annotation_lines += 1

    except Exception as e:

        print(
            f"[{index}/{len(csv_files)}] "
            f"{record_id}: ERROR -> {e}"
        )

        continue

    print(
        f"[{index}/{len(csv_files)}] "
        f"{record_id}: "
        f"{sum(record_counter[record_id].values())} annotations"
    )


# ============================================================
# PRINT SUMMARY
# ============================================================

print()
print("=" * 75)
print("MIT-BIH ANNOTATION SUMMARY")
print("=" * 75)

print()
print(f"ECG records found:             {len(csv_files)}")
print(f"Records with annotations:      {records_with_annotations}")
print(f"Records without annotations:   {records_without_annotations}")

print()
print(f"Total annotation lines:        {total_annotation_lines}")
print(f"Valid annotation lines:        {valid_annotation_lines}")
print(f"Invalid annotation lines:      {invalid_annotation_lines}")

print()
print("=" * 75)
print("ANNOTATION DISTRIBUTION")
print("=" * 75)

print()

if not global_counter:

    print("NO ANNOTATIONS FOUND.")

else:

    print(
        f"{'Symbol':<12}"
        f"{'Count':>12}"
        f"{'Percentage':>15}"
    )

    print("-" * 40)

    total_valid = sum(global_counter.values())

    for symbol, count in global_counter.most_common():

        percentage = (count / total_valid) * 100

        print(
            f"{symbol:<12}"
            f"{count:>12}"
            f"{percentage:>14.2f}%"
        )


# ============================================================
# SAVE GLOBAL DISTRIBUTION
# ============================================================

with open(
    OUTPUT_FILE,
    "w",
    newline="",
    encoding="utf-8"
) as f:

    writer = csv.writer(f)

    writer.writerow(
        [
            "annotation_symbol",
            "count",
            "percentage"
        ]
    )

    total_valid = sum(global_counter.values())

    for symbol, count in global_counter.most_common():

        percentage = (
            (count / total_valid) * 100
            if total_valid > 0
            else 0
        )

        writer.writerow(
            [
                symbol,
                count,
                f"{percentage:.4f}"
            ]
        )


# ============================================================
# SAVE PER-RECORD SUMMARY
# ============================================================

all_symbols = sorted(global_counter.keys())

with open(
    RECORD_SUMMARY_FILE,
    "w",
    newline="",
    encoding="utf-8"
) as f:

    writer = csv.writer(f)

    header = ["record_id"] + all_symbols

    writer.writerow(header)

    for record_id in sorted(record_counter.keys()):

        row = [record_id]

        for symbol in all_symbols:
            row.append(record_counter[record_id].get(symbol, 0))

        writer.writerow(row)


# ============================================================
# FINAL OUTPUT
# ============================================================

print()
print("=" * 75)
print("FILES SAVED")
print("=" * 75)

print()
print(f"1. {OUTPUT_FILE}")
print(f"2. {RECORD_SUMMARY_FILE}")

print()
print("=" * 75)
print("MIT-BIH ANNOTATION ANALYSIS COMPLETE")
print("=" * 75)