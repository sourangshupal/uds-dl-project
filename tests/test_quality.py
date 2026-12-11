from summarizer.training.quality import quality_flags


def test_flags_repetition_and_numbers_not_in_source():
    flags = quality_flags("A study had 40 participants.", "There were 50 people. There were 50 people.")
    assert flags["numbers_absent_from_source"] == ["50"]
    assert flags["repeated_trigram_occurrences"] > 0
    assert flags["duplicate_sentences"] == 1
    assert not flags["empty_summary"]


def test_flags_empty_and_supported_number():
    assert quality_flags("The vote was 63 to 57.", "The winner got 63 votes.")["numbers_absent_from_source"] == []
    assert quality_flags("Article", " ")["empty_summary"]
