from pathlib import Path
import csv
from collections import Counter


# ============================================================
# MIT-BIH SIGNAL STRUCTURE INSPECTION V1
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "datasets" / "mitbih"
OUTPUT_FILE = DATA_DIR / "mitbih_signal_structure.csv"


print("=" * 75)
print("MIT-BIH SIGNAL STRUCTURE INSPECTION V1")
print("=" * 75)

print()
print(f"Dataset directory:")
print(DATA_DIR)


# ============================================================
# FIND ONLY NUMERIC RECORD CSV FILES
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
# STORAGE
# ============================================================

lead_distribution = Counter()
row_counts = Counter()
record_info = []


# ============================================================
# PROCESS RECORDS
# ============================================================

print()
print("=" * 75)
print("PROCESSING SIGNAL FILES")
print("=" * 75)

for index, csv_file in enumerate(csv_files, start=1):

    record_id = csv_file.stem

    try:

        with open(
            csv_file,
            "r",
            encoding="utf-8-sig",
            newline=""
        ) as f:

            reader = csv.reader(f)

            header = next(reader)

            # Clean column names
            header = [
                column.strip().strip("'").strip('"')
                for column in header
            ]

            rows = 0

            for _ in reader:
                rows += 1

        # ----------------------------------------------------
        # Identify signal leads
        # ----------------------------------------------------

        signal_columns = [
            column
            for column in header
            if column.lower() not in {
                "sample #",
                "sample",
                "sample#"
            }
        ]

        lead_string = "|".join(signal_columns)

        for lead in signal_columns:
            lead_distribution[lead] += 1

        row_counts[rows] += 1

        record_info.append(
            {
                "record_id": record_id,
                "rows": rows,
                "columns": "|".join(header),
                "signal_leads": lead_string,
                "lead_count": len(signal_columns),
                "has_sample_column": (
                    "sample #" in [c.lower() for c in header]
                ),
                "has_mlii": "MLII" in signal_columns,
                "has_v5": "V5" in signal_columns,
            }
        )

        print(
            f"[{index}/{len(csv_files)}] "
            f"{record_id}: "
            f"{rows:,} samples | "
            f"leads = {signal_columns}"
        )

    except Exception as e:

        print(
            f"[{index}/{len(csv_files)}] "
            f"{record_id}: ERROR -> {e}"
        )


# ============================================================
# LEAD DISTRIBUTION
# ============================================================

print()
print("=" * 75)
print("LEAD DISTRIBUTION")
print("=" * 75)

print()

for lead, count in lead_distribution.most_common():

    print(
        f"{lead:<10} "
        f"{count:>3} records"
    )


# ============================================================
# SAMPLE LENGTH DISTRIBUTION
# ============================================================

print()
print("=" * 75)
print("SAMPLE LENGTH DISTRIBUTION")
print("=" * 75)

print()

for rows, count in sorted(row_counts.items()):

    print(
        f"{rows:,} samples : "
        f"{count} records"
    )


# ============================================================
# MLII CHECK
# ============================================================

mlii_records = [
    item["record_id"]
    for item in record_info
    if item["has_mlii"]
]

print()
print("=" * 75)
print("MLII AVAILABILITY")
print("=" * 75)

print()
print(
    f"Records with MLII: "
    f"{len(mlii_records)}/{len(csv_files)}"
)

if len(mlii_records) < len(csv_files):

    missing = [
        item["record_id"]
        for item in record_info
        if not item["has_mlii"]
    ]

    print()
    print("Records without MLII:")
    print(", ".join(missing))


# ============================================================
# SAVE STRUCTURE REPORT
# ============================================================

with open(
    OUTPUT_FILE,
    "w",
    newline="",
    encoding="utf-8"
) as f:

    writer = csv.DictWriter(
        f,
        fieldnames=[
            "record_id",
            "rows",
            "columns",
            "signal_leads",
            "lead_count",
            "has_sample_column",
            "has_mlii",
            "has_v5"
        ]
    )

    writer.writeheader()

    writer.writerows(record_info)


# ============================================================
# COMPLETE
# ============================================================

print()
print("=" * 75)
print("MIT-BIH SIGNAL STRUCTURE INSPECTION COMPLETE")
print("=" * 75)

print()
print(f"Report saved:")
print(OUTPUT_FILE)