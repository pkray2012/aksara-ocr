from aksara_ocr.metrics import align, clean, levenshtein


def test_levenshtein():
    assert levenshtein("", "") == 0
    assert levenshtein("ꦲꦤ", "ꦲꦤꦕ") == 1
    assert levenshtein("kitten", "sitting") == 3


def test_clean_drops_whitespace_and_format_chars():
    assert clean("ꦏ꧀\u200cꦠ  ꦤ\n") == "ꦏ꧀ꦠꦤ"


def test_align_pairs():
    assert align("abc", "abd") == [("a", "a"), ("b", "b"), ("c", "d")]
    assert align("ab", "b") == [("a", None), ("b", "b")]
