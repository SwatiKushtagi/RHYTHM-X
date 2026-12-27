from pathlib import Path
from collections import Counter, defaultdict
import csv


# ============================================================
# MIT-BIH BEAT CLASS ANALYSIS V1
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "datasets" / "mitbih"

OUTPUT_FILE = DATA_DIR / "mitbih_beat_distribution.csv"
RECORD_FILE = DATA_DIR / "mitbih_beat_record_summary.csv"


print("=" * 75)
print("MIT-BIH BEAT CLASS ANALYSIS V1")
print("=" * 75)

print()
print(f"Dataset directory:")
print(DATA_DIR)


# ============================================================
# STANDARD MIT-BIH BEAT ANNOTATIONS
# ============================================================

BEAT_SYMBOLS = {
    "N": "Normal beat",
    "L": "Left bundle branch block beat",
    "R": "Right bundle branch block beat",
    "B": "Bundle branch block beat",
    "A": "Atrial premature beat",
    "a": "Aberrated atrial premature beat",
    "J": "Nodal premature beat",
    "S": "Supraventricular premature beat",
    "V": "Premature ventricular contraction",
    "r": "R-on-T premature ventricular contraction",
    "F": "Fusion of ventricular and normal beat",
    "e": "Atrial escape beat",
    "j": "Nodal escape beat",
    "n": "Supraventricular escape beat",
    "E": "Ventricular escape beat",
    "/": "Paced beat",
    "f": "Fusion of paced and normal beat",
    "Q": "Unclassifiable beat",
    "?": "Beat not classified"
}


# ============================================================
# FIND RECORDS
# ============================================================

csv_files = sorted(
    [
        f for f in DATA_DIR.glob("*.csv")
        if f.stem.isdigit()
    ],
    key=lambda x: int(x.stem)
)

print()
print(f"ECG records found: {len(csv_files)}")


# ============================================================
# COUNTERS
# ============================================================

global_counter = Counter()

record_counter = defaultdict(Counter)

nonbeat_counter = Counter()

total_lines = 0
beat_annotations = 0
nonbeat_annotations = 0


# ============================================================
# PROCESS RECORDS
# ============================================================

print()
print("=" * 75)
print("PROCESSING RECORDS")
print("=" * 75)

for index, csv_file in enumerate(csv_files, start=1):

    record_id = csv_file.stem

    annotation_file = DATA_DIR / f"{record_id}annotations.txt"

    if not annotation_file.exists():
        print(
            f"[{index}/{len(csv_files)}] "
            f"{record_id}: annotation file missing"
        )
        continue

    with open(
        annotation_file,
        "r",
        encoding="utf-8",
        errors="ignore"
    ) as f:

        for line in f:

            line = line.strip()

            if not line:
                continue

            total_lines += 1

            parts = line.split()

            if len(parts) < 2:
                continue

            symbol = None

            for token in parts[1:]:

                token = token.strip()

                if len(token) == 1 and not token.isdigit():
                    symbol = token
                    break

            if symbol is None:
                continue

            if symbol in BEAT_SYMBOLS:

                global_counter[symbol] += 1
                record_counter[record_id][symbol] += 1

                beat_annotations += 1

            else:

                nonbeat_counter[symbol] += 1
                nonbeat_annotations += 1

    print(
        f"[{index}/{len(csv_files)}] "
        f"{record_id}: "
        f"{sum(record_counter[record_id].values())} beat annotations"
    )


# ============================================================
# GLOBAL SUMMARY
# ============================================================

print()
print("=" * 75)
print("BEAT ANNOTATION DISTRIBUTION")
print("=" * 75)

print()

print(
    f"{'Symbol':<10}"
    f"{'Meaning':<45}"
    f"{'Count':>12}"
    f"{'Percentage':>14}"
)

print("-" * 85)

for symbol, count in global_counter.most_common():

    percentage = (
        count / beat_annotations * 100
        if beat_annotations > 0
        else 0
    )

    print(
        f"{symbol:<10}"
        f"{BEAT_SYMBOLS[symbol]:<45}"
        f"{count:>12}"
        f"{percentage:>13.2f}%"
    )


# ============================================================
# NON-BEAT SUMMARY
# ============================================================

print()
print("=" * 75)
print("NON-BEAT ANNOTATIONS")
print("=" * 75)

print()

for symbol, count in nonbeat_counter.most_common():

    print(
        f"{symbol:<10}"
        f"{count:>10}"
    )


# ============================================================
# TOTALS
# ============================================================

print()
print("=" * 75)
print("TOTALS")
print("=" * 75)

print()
print(f"Total annotation lines: {total_lines}")
print(f"Beat annotations:       {beat_annotations}")
print(f"Non-beat annotations:   {nonbeat_annotations}")


# ============================================================
# SAVE GLOBAL BEAT DISTRIBUTION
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
            "symbol",
            "meaning",
            "count",
            "percentage"
        ]
    )

    for symbol, count in global_counter.most_common():

        percentage = (
            count / beat_annotations * 100
            if beat_annotations > 0
            else 0
        )

        writer.writerow(
            [
                symbol,
                BEAT_SYMBOLS[symbol],
                count,
                f"{percentage:.4f}"
            ]
        )


# ============================================================
# SAVE RECORD-LEVEL DISTRIBUTION
# ============================================================

all_symbols = list(BEAT_SYMBOLS.keys())

with open(
    RECORD_FILE,
    "w",
    newline="",
    encoding="utf-8"
) as f:

    writer = csv.writer(f)

    writer.writerow(
        ["record_id"] + all_symbols
    )

    for record_id in sorted(record_counter.keys()):

        row = [record_id]

        for symbol in all_symbols:

            row.append(
                record_counter[record_id].get(symbol, 0)
            )

        writer.writerow(row)


# ============================================================
# COMPLETE
# ============================================================

print()
print("=" * 75)
print("MIT-BIH BEAT ANALYSIS COMPLETE")
print("=" * 75)

print()
print(f"Saved:")
print(OUTPUT_FILE)
print(RECORD_FILE)