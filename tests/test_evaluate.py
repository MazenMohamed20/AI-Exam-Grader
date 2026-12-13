import pytest

from evaluate import (
    character_error_rate,
    edit_distance,
    load_samples,
    score,
    word_error_rate,
)


def test_edit_distance_identical():
    assert edit_distance("مرحبا", "مرحبا") == 0


def test_edit_distance_substitution():
    assert edit_distance("cat", "cut") == 1


def test_edit_distance_insertion_and_deletion():
    assert edit_distance("", "abc") == 3
    assert edit_distance("abc", "") == 3
    assert edit_distance("abc", "ac") == 1


def test_edit_distance_is_symmetric():
    assert edit_distance("kitten", "sitting") == edit_distance("sitting", "kitten") == 3


def test_cer_perfect_match():
    assert character_error_rate("نص عربي", "نص عربي") == 0


def test_cer_counts_edits_over_reference_length():
    assert character_error_rate("abcd", "abce") == pytest.approx(0.25)


def test_cer_is_none_for_empty_reference():
    assert character_error_rate("", "anything") is None


def test_wer_uses_words():
    assert word_error_rate("one two three", "one two four") == pytest.approx(1 / 3)
    assert word_error_rate("one two", "one two") == 0


def test_score_aggregates_edits():
    rows, summary = score(
        [
            ("a", "hello world", "hello word"),
            ("b", "hello world", "hello world"),
        ]
    )
    assert summary["samples"] == 2
    assert summary["exact_matches"] == 1
    assert summary["cer"] == pytest.approx(1 / 22)
    assert summary["wer"] == pytest.approx(1 / 4)
    assert rows[0]["character_edits"] == 1


def test_load_samples_reads_csv(tmp_path):
    path = tmp_path / "samples.csv"
    path.write_text(
        "id,reference,prediction\nline-1,نص,نص\nline-2,نص,نصا\n", encoding="utf-8"
    )
    samples = load_samples(path)
    assert samples == [("line-1", "نص", "نص"), ("line-2", "نص", "نصا")]


def test_load_samples_rejects_missing_columns(tmp_path):
    path = tmp_path / "bad.csv"
    path.write_text("id,text\n1,hello\n", encoding="utf-8")
    with pytest.raises(SystemExit):
        load_samples(path)
