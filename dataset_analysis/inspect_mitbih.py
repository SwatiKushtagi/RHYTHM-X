from pathlib import Path
import sys
from collections import Counter
import csv
import json
import pandas as pd


# ---------------------------------------------------------
# Parse MIT-BIH annotation file
# ---------------------------------------------------------
def parse_annotation_file(path: Path):
    """
    Parse MIT-BIH annotation TXT file.

    Expected format:
        0:00.214  77  N  0  0  0

    Returns:
        [(sample_index, annotation_type), ...]
    """

    records = []

    try:
        with path.open(
            "r",
            encoding="utf-8",
            errors="replace"
        ) as f:

            for raw in f:

                line = raw.strip()

                if not line:
                    continue

                if line.startswith("#"):
                    continue

                parts = line.split()

                if len(parts) < 3:
                    continue

                # Sample number
                try:
                    sample = int(float(parts[1]))
                except Exception:
                    try:
                        sample = int(float(parts[0]))
                    except Exception:
                        continue

                annotation_type = parts[2]

                records.append(
                    (sample, annotation_type)
                )

    except Exception as e:
        print(f"Annotation error: {path}")
        print(e)

    return records


# ---------------------------------------------------------
# Find ECG signal columns
# ---------------------------------------------------------
def find_signal_columns(df):

    excluded_columns = {
        "sample #",
        "sample",
        "time",
        "timestamp"
    }

    signal_columns = []

    for column in df.columns:

        column_clean = column.strip().lower()

        if column_clean in excluded_columns:
            continue

        # Check whether column contains numeric ECG data
        numeric_values = pd.to_numeric(
            df[column],
            errors="coerce"
        )

        if numeric_values.notna().sum() > 100:

            signal_columns.append(column)

    return signal_columns


# ---------------------------------------------------------
# Main
# ---------------------------------------------------------
def main():

    project_root = Path(__file__).resolve().parents[1]

    mitbih_dir = (
        project_root /
        "datasets" /
        "mitbih"
    )

    output_dir = (
        project_root /
        "dataset_analysis"
    )

    if not mitbih_dir.exists():

        print(
            f"Dataset not found:\n{mitbih_dir}"
        )

        sys.exit(1)

    print()
    print("=" * 70)
    print("MIT-BIH DATASET INSPECTION")
    print("=" * 70)

    print()
    print("Dataset location:")
    print(mitbih_dir)

    # -----------------------------------------------------
    # Find CSV files
    # -----------------------------------------------------

    csv_files = sorted(
        [
            p
            for p in mitbih_dir.rglob("*.csv")
            if p.is_file()
        ]
    )

    # -----------------------------------------------------
    # Find annotation files
    # -----------------------------------------------------

    annotation_map = {
        p.name.lower(): p
        for p in mitbih_dir.rglob("*")
        if p.is_file()
        and p.suffix.lower() == ".txt"
    }

    print()
    print(f"CSV ECG records found: {len(csv_files)}")
    print(
        f"Annotation files found: "
        f"{len(annotation_map)}"
    )

    # -----------------------------------------------------
    # Statistics
    # -----------------------------------------------------

    total_samples = 0
    total_annotations = 0

    successful_records = 0
    error_records = 0

    global_annotation_counter = Counter()

    record_summaries = []
    annotation_rows = []
    error_rows = []

    # -----------------------------------------------------
    # Process records
    # -----------------------------------------------------

    for index, csv_path in enumerate(
        csv_files,
        start=1
    ):

        record = csv_path.stem

        print(
            f"[{index}/{len(csv_files)}] "
            f"Processing record {record}"
        )

        summary = {
            "record": record,
            "csv_path": str(
                csv_path.relative_to(project_root)
            )
        }

        try:

            df = pd.read_csv(csv_path)

            # ---------------------------------------------
            # Display first record structure
            # ---------------------------------------------

            if index == 1:

                print()
                print("Detected CSV columns:")
                print(list(df.columns))

                print()
                print("First 5 rows:")
                print(df.head())

            # ---------------------------------------------
            # Find signal columns automatically
            # ---------------------------------------------

            signal_columns = find_signal_columns(df)

            if not signal_columns:

                raise ValueError(
                    "No numeric ECG signal columns found"
                )

            # ---------------------------------------------
            # Sample column
            # ---------------------------------------------

            sample_column = None

            for column in df.columns:

                if column.strip().lower() == "sample #":

                    sample_column = column
                    break

            # ---------------------------------------------
            # Basic information
            # ---------------------------------------------

            n_samples = len(df)

            total_samples += n_samples

            summary["samples"] = n_samples

            summary["signal_columns"] = ",".join(
                signal_columns
            )

            summary["number_of_leads"] = len(
                signal_columns
            )

            # ---------------------------------------------
            # Missing values
            # ---------------------------------------------

            for signal in signal_columns:

                numeric_signal = pd.to_numeric(
                    df[signal],
                    errors="coerce"
                )

                summary[
                    f"{signal}_missing"
                ] = int(
                    numeric_signal.isna().sum()
                )

            # ---------------------------------------------
            # Statistics for each signal
            # ---------------------------------------------

            for signal in signal_columns:

                values = pd.to_numeric(
                    df[signal],
                    errors="coerce"
                ).dropna()

                if len(values) > 0:

                    summary[
                        f"{signal}_mean"
                    ] = float(values.mean())

                    summary[
                        f"{signal}_std"
                    ] = float(values.std())

                    summary[
                        f"{signal}_min"
                    ] = float(values.min())

                    summary[
                        f"{signal}_max"
                    ] = float(values.max())

            # ---------------------------------------------
            # Sample duplicates
            # ---------------------------------------------

            if sample_column:

                summary[
                    "sample_duplicates"
                ] = int(
                    df[sample_column].duplicated().sum()
                )

            else:

                summary[
                    "sample_duplicates"
                ] = ""

            # ---------------------------------------------
            # Annotation file
            # ---------------------------------------------

            annotation_filename = (
                f"{record}annotations.txt"
            )

            annotation_path = annotation_map.get(
                annotation_filename.lower()
            )

            annotations = []

            if annotation_path:

                annotations = parse_annotation_file(
                    annotation_path
                )

            summary[
                "annotation_count"
            ] = len(annotations)

            total_annotations += len(annotations)

            per_record_counter = Counter()

            for sample_index, annotation_type in annotations:

                per_record_counter[
                    annotation_type
                ] += 1

                global_annotation_counter[
                    annotation_type
                ] += 1

                annotation_rows.append(
                    {
                        "record": record,
                        "sample": sample_index,
                        "type": annotation_type
                    }
                )

            summary[
                "annotation_type_distribution"
            ] = json.dumps(
                dict(per_record_counter)
            )

            # ---------------------------------------------
            # Check annotation positions
            # ---------------------------------------------

            invalid_annotations = 0

            for sample_index, _ in annotations:

                if (
                    sample_index < 0
                    or
                    sample_index >= n_samples
                ):

                    invalid_annotations += 1

            summary[
                "invalid_annotation_positions"
            ] = invalid_annotations

            # ---------------------------------------------
            # Success
            # ---------------------------------------------

            summary["status"] = "OK"

            successful_records += 1

        except Exception as e:

            error_records += 1

            summary["status"] = "ERROR"
            summary["error"] = str(e)

            error_rows.append(
                {
                    "record": record,
                    "file": str(csv_path),
                    "error": str(e)
                }
            )

            print()
            print(
                f"ERROR processing record {record}:"
            )
            print(e)

        record_summaries.append(summary)

    # -----------------------------------------------------
    # Create output directory
    # -----------------------------------------------------

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    # -----------------------------------------------------
    # Annotation distribution
    # -----------------------------------------------------

    distribution_file = (
        output_dir /
        "mitbih_annotation_distribution.csv"
    )

    with distribution_file.open(
        "w",
        newline="",
        encoding="utf-8"
    ) as f:

        writer = csv.writer(f)

        writer.writerow(
            ["Type", "Count"]
        )

        for annotation_type, count in (
            global_annotation_counter
            .most_common()
        ):

            writer.writerow(
                [
                    annotation_type,
                    count
                ]
            )

    # -----------------------------------------------------
    # Record summary
    # -----------------------------------------------------

    record_file = (
        output_dir /
        "mitbih_record_summary.csv"
    )

    # Collect all keys dynamically
    fields = set()

    for row in record_summaries:

        fields.update(
            row.keys()
        )

    fields = sorted(fields)

    with record_file.open(
        "w",
        newline="",
        encoding="utf-8"
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=fields
        )

        writer.writeheader()

        for row in record_summaries:

            writer.writerow(row)

    # -----------------------------------------------------
    # Annotation records
    # -----------------------------------------------------

    annotation_file = (
        output_dir /
        "mitbih_annotation_records.csv"
    )

    with annotation_file.open(
        "w",
        newline="",
        encoding="utf-8"
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=[
                "record",
                "sample",
                "type"
            ]
        )

        writer.writeheader()

        writer.writerows(
            annotation_rows
        )

    # -----------------------------------------------------
    # Errors
    # -----------------------------------------------------

    error_file = (
        output_dir /
        "mitbih_errors.csv"
    )

    with error_file.open(
        "w",
        newline="",
        encoding="utf-8"
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=[
                "record",
                "file",
                "error"
            ]
        )

        writer.writeheader()

        writer.writerows(
            error_rows
        )

    # -----------------------------------------------------
    # Final report
    # -----------------------------------------------------

    print()
    print("=" * 70)
    print("MIT-BIH INSPECTION REPORT")
    print("=" * 70)

    print()
    print(
        f"Total ECG records: "
        f"{len(csv_files)}"
    )

    print(
        f"Successfully processed: "
        f"{successful_records}"
    )

    print(
        f"Records with errors: "
        f"{error_records}"
    )

    print(
        f"Total ECG samples: "
        f"{total_samples:,}"
    )

    print(
        f"Total annotations: "
        f"{total_annotations:,}"
    )

    print(
        f"Unique annotation types: "
        f"{len(global_annotation_counter)}"
    )

    print()
    print("ANNOTATION DISTRIBUTION")

    for annotation_type, count in (
        global_annotation_counter
        .most_common()
    ):

        print(
            f"{annotation_type}: "
            f"{count:,}"
        )

    print()
    print("OUTPUT FILES")

    print(distribution_file)
    print(record_file)
    print(annotation_file)
    print(error_file)

    print()
    print(
        "MIT-BIH inspection completed."
    )


if __name__ == "__main__":
    main()