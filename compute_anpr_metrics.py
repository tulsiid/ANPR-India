
import csv
import sys
from pathlib import Path
from collections import Counter, defaultdict


def levenshtein_alignment(reference, prediction):
    """Return edit distance and character-level edit operations."""
    m = len(reference)
    n = len(prediction)

    dp = [[0] * (n + 1) for _ in range(m + 1)]

    for i in range(m + 1):
        dp[i][0] = i
    for j in range(n + 1):
        dp[0][j] = j

    for i in range(1, m + 1):
        for j in range(1, n + 1):
            cost = 0 if reference[i - 1] == prediction[j - 1] else 1
            dp[i][j] = min(
                dp[i - 1][j] + 1,
                dp[i][j - 1] + 1,
                dp[i - 1][j - 1] + cost
            )

    substitutions = Counter()
    insertions = 0
    deletions = 0

    i, j = m, n

    while i > 0 or j > 0:
        if i > 0 and j > 0:
            cost = 0 if reference[i - 1] == prediction[j - 1] else 1

            if dp[i][j] == dp[i - 1][j - 1] + cost:
                if cost == 1:
                    substitutions[(reference[i - 1], prediction[j - 1])] += 1
                i -= 1
                j -= 1
                continue

        if i > 0 and dp[i][j] == dp[i - 1][j] + 1:
            deletions += 1
            i -= 1
        else:
            insertions += 1
            j -= 1

    return dp[m][n], substitutions, insertions, deletions


def main():
    base_dir = Path(__file__).resolve().parent

    input_file = Path(sys.argv[1]) if len(sys.argv) > 1 else (
        base_dir / "All_merge_locked_plates_annotation.csv"
    )

    if not input_file.exists():
        print("ERROR: CSV file not found:", input_file)
        return

    with input_file.open("r", newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        rows = list(reader)
        fieldnames = reader.fieldnames or []

    required = {
        "status", "predicted_locked_plate", "ground_truth_plate",
        "segment_id"
    }

    missing = required - set(fieldnames)
    if missing:
        print("ERROR: Missing CSV columns:", ", ".join(sorted(missing)))
        return

    evaluated = []

    for row in rows:
        if row.get("status", "").strip().upper() != "LOCKED":
            continue

        prediction = row.get("predicted_locked_plate", "").strip().upper()
        reference = row.get("ground_truth_plate", "").strip().upper()

        if not prediction or not reference:
            continue

        distance, substitutions, insertions, deletions = (
            levenshtein_alignment(reference, prediction)
        )

        row["exact_match"] = str(prediction == reference).upper()
        row["edit_distance"] = str(distance)
        row["substitutions"] = str(sum(substitutions.values()))
        row["insertions"] = str(insertions)
        row["deletions"] = str(deletions)

        evaluated.append({
            "row": row,
            "segment": row.get("segment_id", "Unknown"),
            "reference": reference,
            "prediction": prediction,
            "distance": distance,
            "substitutions": substitutions,
            "insertions": insertions,
            "deletions": deletions
        })

    if not evaluated:
        print("No eligible LOCKED records with both prediction and ground truth.")
        return

    total = len(evaluated)
    correct = sum(item["reference"] == item["prediction"] for item in evaluated)
    total_chars = sum(len(item["reference"]) for item in evaluated)
    total_edits = sum(item["distance"] for item in evaluated)

    all_substitutions = Counter()
    total_insertions = 0
    total_deletions = 0
    segment_data = defaultdict(list)

    for item in evaluated:
        all_substitutions.update(item["substitutions"])
        total_insertions += item["insertions"]
        total_deletions += item["deletions"]
        segment_data[item["segment"]].append(item)

    print("\n========== ANPR EVALUATION ==========")
    print("Input CSV:", input_file.name)
    print("Eligible LOCKED records:", total)
    print("Exact matches:", correct)
    print("Mismatches:", total - correct)
    print("Exact-match accuracy: {:.2f}%".format(100 * correct / total))
    print("Total edit distance:", total_edits)
    print("Total ground-truth characters:", total_chars)
    print("CER: {:.2f}%".format(
        100 * total_edits / total_chars if total_chars else 0
    ))
    print("Substitutions:", sum(all_substitutions.values()))
    print("Insertions:", total_insertions)
    print("Deletions:", total_deletions)

    print("\n========== SEGMENT-WISE RESULTS ==========")
    print("{:<18} {:>8} {:>10} {:>12} {:>10}".format(
        "Segment", "Records", "Correct", "Accuracy", "Edit Dist."
    ))

    for segment in sorted(segment_data):
        items = segment_data[segment]
        segment_correct = sum(
            item["reference"] == item["prediction"] for item in items
        )
        segment_edits = sum(item["distance"] for item in items)
        accuracy = 100 * segment_correct / len(items)

        print("{:<18} {:>8} {:>10} {:>11.2f}% {:>10}".format(
            segment, len(items), segment_correct, accuracy, segment_edits
        ))

    print("\n========== CHARACTER CONFUSIONS ==========")
    if all_substitutions:
        for (actual, predicted), count in all_substitutions.most_common():
            print("{} -> {} : {}".format(actual, predicted, count))
    else:
        print("No character substitutions.")

    output_file = input_file.with_name(
        input_file.stem + "_evaluated.csv"
    )

    # Preserve all original columns and append metric columns if needed.
    output_fields = list(fieldnames)
    for column in [
        "exact_match", "edit_distance", "substitutions",
        "insertions", "deletions"
    ]:
        if column not in output_fields:
            output_fields.append(column)

    with output_file.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=output_fields)
        writer.writeheader()
        writer.writerows(rows)

    print("\nEvaluated CSV saved to:", output_file)


if __name__ == "__main__":
    main()
