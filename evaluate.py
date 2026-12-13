"""Score the handwriting recognizer against a set of known transcripts.

Input is a CSV with a header row and three columns: id, reference, prediction.
`reference` is the text a human reads in the image, `prediction` is what the
model produced for it.

    python evaluate.py samples.csv
    python evaluate.py samples.csv --json-out report.json

It prints a line per sample and a summary, and computes two figures:

- CER, character error rate: character edits divided by reference characters.
- WER, word error rate: word edits divided by reference words.

Both are 0 when the prediction matches the reference exactly. They can go above
1 when the prediction is much longer than the reference.
"""

import argparse
import csv
import json
import sys


def edit_distance(reference, hypothesis):
    """Levenshtein distance between two sequences."""
    if len(reference) < len(hypothesis):
        reference, hypothesis = hypothesis, reference

    previous = list(range(len(hypothesis) + 1))

    for i, ref_item in enumerate(reference, start=1):
        current = [i]

        for j, hyp_item in enumerate(hypothesis, start=1):
            insert = previous[j] + 1
            delete = current[j - 1] + 1
            substitute = previous[j - 1] + (ref_item != hyp_item)
            current.append(min(insert, delete, substitute))

        previous = current

    return previous[-1]


def character_error_rate(reference, hypothesis):
    """Character edits over reference characters, or None if the reference is empty."""
    if not reference:
        return None
    return edit_distance(reference, hypothesis) / len(reference)


def word_error_rate(reference, hypothesis):
    """Word edits over reference words, or None if the reference is empty."""
    ref_words = reference.split()
    hyp_words = hypothesis.split()
    if not ref_words:
        return None
    return edit_distance(ref_words, hyp_words) / len(ref_words)


def load_samples(path):
    """Read the CSV into a list of (id, reference, prediction) tuples."""
    with open(path, newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        missing = {"reference", "prediction"} - set(reader.fieldnames or [])
        if missing:
            raise SystemExit(
                "CSV is missing the column(s): %s" % ", ".join(sorted(missing))
            )

        samples = []
        for number, row in enumerate(reader, start=2):
            samples.append(
                (
                    row.get("id") or "row-%d" % number,
                    row.get("reference") or "",
                    row.get("prediction") or "",
                )
            )
    return samples


def score(samples):
    """Per-sample and aggregate scores for a list of samples."""
    rows = []
    total_char_edits = 0
    total_ref_chars = 0
    total_word_edits = 0
    total_ref_words = 0

    for sample_id, reference, prediction in samples:
        char_edits = edit_distance(reference, prediction)
        ref_words = reference.split()
        word_edits = edit_distance(ref_words, prediction.split())

        rows.append(
            {
                "id": sample_id,
                "reference": reference,
                "prediction": prediction,
                "character_edits": char_edits,
                "reference_characters": len(reference),
                "cer": character_error_rate(reference, prediction),
                "word_edits": word_edits,
                "reference_words": len(ref_words),
                "wer": word_error_rate(reference, prediction),
            }
        )

        total_char_edits += char_edits
        total_ref_chars += len(reference)
        total_word_edits += word_edits
        total_ref_words += len(ref_words)

    summary = {
        "samples": len(rows),
        "exact_matches": sum(1 for row in rows if row["character_edits"] == 0),
        "cer": (total_char_edits / total_ref_chars) if total_ref_chars else None,
        "wer": (total_word_edits / total_ref_words) if total_ref_words else None,
        "reference_characters": total_ref_chars,
        "reference_words": total_ref_words,
    }

    return rows, summary


def format_rate(value):
    return "n/a" if value is None else "%.4f" % value


def main():
    parser = argparse.ArgumentParser(
        description="Score Arabic handwriting predictions against known transcripts"
    )
    parser.add_argument("csv", help="CSV with id, reference and prediction columns")
    parser.add_argument(
        "--json-out",
        help="write the per-sample rows and the summary to this JSON file",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="print only the summary line",
    )
    args = parser.parse_args()

    rows, summary = score(load_samples(args.csv))

    if not rows:
        print("No samples found in %s" % args.csv)
        return 1

    if not args.quiet:
        for row in rows:
            print(
                "%-12s CER %s  WER %s  %d/%d chars"
                % (
                    row["id"],
                    format_rate(row["cer"]),
                    format_rate(row["wer"]),
                    row["character_edits"],
                    row["reference_characters"],
                )
            )
            if row["character_edits"]:
                print("  reference: %s" % row["reference"])
                print("  predicted: %s" % row["prediction"])

    print(
        "samples %d | exact %d | CER %s | WER %s"
        % (
            summary["samples"],
            summary["exact_matches"],
            format_rate(summary["cer"]),
            format_rate(summary["wer"]),
        )
    )

    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as handle:
            json.dump({"summary": summary, "rows": rows}, handle, ensure_ascii=False, indent=2)
        print("wrote %s" % args.json_out)

    return 0


if __name__ == "__main__":
    sys.exit(main())
