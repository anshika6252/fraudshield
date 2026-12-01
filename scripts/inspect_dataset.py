"""Validate and summarize the public ULB credit card fraud CSV."""

import argparse
import csv
import math
from pathlib import Path

COLUMNS = ("Time", *(f"V{index}" for index in range(1, 29)), "Amount", "Class")


def count_classes(path: Path) -> tuple[int, int]:
    legitimate = fraud = 0
    try:
        with path.open(encoding="utf-8-sig", newline="") as source:
            reader = csv.reader(source, strict=True)
            header = next(reader, [])
            if len(header) != len(COLUMNS) or set(header) != set(COLUMNS):
                raise ValueError("Expected exactly Time, V1–V28, Amount, and Class columns.")

            class_index = header.index("Class")
            for row in reader:
                line = reader.line_num
                if len(row) != len(header):
                    raise ValueError(f"Line {line}: expected {len(header)} fields.")
                label = row[class_index].strip()
                if label not in {"0", "1"}:
                    raise ValueError(f"Line {line}: Class must be 0 or 1.")
                for index, name in enumerate(header):
                    if index == class_index:
                        continue
                    try:
                        valid = math.isfinite(float(row[index]))
                    except ValueError:
                        valid = False
                    if not valid:
                        raise ValueError(f"Line {line}: {name} must be a finite number.")
                if label == "1":
                    fraud += 1
                else:
                    legitimate += 1
    except csv.Error as error:
        raise ValueError(f"Malformed CSV near line {reader.line_num}.") from error

    if legitimate + fraud == 0:
        raise ValueError("The CSV contains no transaction rows.")
    return legitimate, fraud


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv_path", type=Path, help="Path to creditcard.csv")
    args = parser.parse_args()
    try:
        legitimate, fraud = count_classes(args.csv_path)
    except (OSError, ValueError) as error:
        parser.exit(1, f"Dataset inspection failed: {error}\n")

    total = legitimate + fraud
    print("Validated schema: Time, V1–V28, Amount, Class")
    print(f"Total transactions: {total:,}")
    print(f"Legitimate (0): {legitimate:,} ({legitimate / total:.3%})")
    print(f"Fraud (1): {fraud:,} ({fraud / total:.3%})")


if __name__ == "__main__":
    main()
