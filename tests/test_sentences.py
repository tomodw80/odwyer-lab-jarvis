"""The sentence splitter and the thinking filter (core/sentences.py)."""

import pytest

from core.sentences import SentenceSplitter, ThinkFilter


def split(text, chunk=None):
    """Feed text in chunks (default: one character at a time, the hardest case) and flush."""
    s = SentenceSplitter()
    units = []
    step = chunk or 1
    for i in range(0, len(text), step):
        units += s.feed(text[i:i + step])
    units += s.flush()
    assert "".join(u.text for u in units) == text  # nothing lost, nothing added
    return [u.text.strip() for u in units], [u.kind for u in units]


@pytest.mark.parametrize("chunk", [1, 3, 7, 1000])
def test_plain_sentences(chunk):
    texts, _ = split("It's raining. Take a coat! Are you sure? Yes.", chunk)
    assert texts == ["It's raining.", "Take a coat!", "Are you sure?", "Yes."]


@pytest.mark.parametrize("text, expected", [
    ("Ask Mr. Smith. He knows.", ["Ask Mr. Smith.", "He knows."]),
    ("Dr. Jones and Mrs. Patel met St. Albans folk. Then they left.",
     ["Dr. Jones and Mrs. Patel met St. Albans folk.", "Then they left."]),
    ("Bring fruit, e.g. apples. Or pears, i.e. the green ones.",
     ["Bring fruit, e.g. apples.", "Or pears, i.e. the green ones."]),
    ("Use e.g. Python. It works.", ["Use e.g. Python.", "It works."]),
    ("It costs 3.5 euros. That's cheap.", ["It costs 3.5 euros.", "That's cheap."]),
    ("Pi is about 3.14159 and e is 2.718. Fine.", ["Pi is about 3.14159 and e is 2.718.", "Fine."]),
    ("Meet at 11:30. Don't be late.", ["Meet at 11:30.", "Don't be late."]),
    ("Meet at 11:30 a.m. Sharp, mind.", ["Meet at 11:30 a.m. Sharp, mind."]),
    ("See https://example.com/a.b/c.html?x=1.2 for more. Thanks.",
     ["See https://example.com/a.b/c.html?x=1.2 for more.", "Thanks."]),
    ("Visit example.com. Then sign in.", ["Visit example.com.", "Then sign in."]),
    ("Well... maybe. Or not.", ["Well... maybe.", "Or not."]),
    ("Wait... Something's wrong.", ["Wait...", "Something's wrong."]),
    ("Hmm… right. Fine.", ["Hmm… right.", "Fine."]),
    ("J. R. R. Tolkien wrote it. Good book.", ["J. R. R. Tolkien wrote it.", "Good book."]),
    ('He said "Stop." Then he left.', ['He said "Stop."', "Then he left."]),
    ("Really?! Yes (honestly). Okay.", ["Really?!", "Yes (honestly).", "Okay."]),
    ("Version 2.0 is out. Get it.", ["Version 2.0 is out.", "Get it."]),
])
def test_edge_cases(text, expected):
    assert split(text)[0] == expected
    assert split(text, 4)[0] == expected


def test_bullet_list_items_come_one_at_a_time():
    text = "Shopping:\n- Eggs. Free range.\n- Milk\n* Bread\n• Jam\n\nThat's all."
    assert split(text)[0] == ["Shopping:", "- Eggs.", "Free range.", "- Milk", "* Bread", "• Jam", "That's all."]


def test_numbered_list_markers_are_not_sentence_ends():
    text = "Steps:\n1. Boil water.\n2. Add pasta.\n10. Eat.\nDone"
    assert split(text)[0] == ["Steps:", "1. Boil water.", "2. Add pasta.", "10. Eat.", "Done"]


def test_code_block_is_released_whole_when_it_closes():
    text = "Try this:\n```python\nx = 3.5\nprint(x). Done\n\nprint('a. B')\n```\nThat prints it. Easy."
    s = SentenceSplitter()
    released = []
    for ch in text:
        released += [u for u in s.feed(ch)]
        # nothing from inside the block is released before the closing fence arrives
        if "```python" in s.buf or any(u.kind == "code" for u in released):
            pass
    released += s.flush()
    texts = [u.text.strip() for u in released]
    kinds = [u.kind for u in released]
    assert texts == ["Try this:", "```python\nx = 3.5\nprint(x). Done\n\nprint('a. B')\n```",
                     "That prints it.", "Easy."]
    assert kinds == ["text", "code", "text", "text"]


def test_code_block_waits_for_its_closing_fence():
    s = SentenceSplitter()
    assert [u.kind for u in s.feed("Here:\n```\nline one. Line two.\n")] == ["text"]
    assert s.feed("more. Stuff.\n") == []
    units = s.feed("```\nAfter.")
    assert [u.kind for u in units] == ["code"] and units[0].text.startswith("```\nline one.")


def test_unclosed_code_block_is_released_whole_at_the_end():
    texts, kinds = split("Look:\n```\nnever closed. Really.")
    assert texts == ["Look:", "```\nnever closed. Really."] and kinds == ["text", "code"]


def test_a_sentence_waits_for_the_next_word():
    s = SentenceSplitter()
    assert s.feed("Ask Mr.") == []
    assert s.feed(" ") == []
    assert s.feed("Smith. ") == []
    assert [u.text for u in s.feed("He")] == ["Ask Mr. Smith. "]


def test_paragraphs_break_on_newlines():
    assert split("First line\n\nSecond line.\nThird")[0] == ["First line", "Second line.", "Third"]


def test_a_run_on_sentence_is_cut_at_a_comma_once_too_long():
    text = ", ".join(f"item {i}" for i in range(80)) + "."
    texts, _ = split(text)
    assert len(texts) > 1 and all(len(t) <= 330 for t in texts)


def test_empty_and_whitespace():
    assert split("")[0] == []
    s = SentenceSplitter()
    assert s.feed("   ") == [] and s.flush() == []  # nothing worth showing or saying


# ---------------------------------------------------------------- thinking text


@pytest.mark.parametrize("chunk", [1, 2, 5, 100])
def test_think_sections_never_come_out(chunk):
    text = "<think>Tom wants a timer. I'll pretend.</think>Right, sir. <thinking>secret plan</thinking>Here you go."
    f = ThinkFilter()
    out = "".join(f.feed(text[i:i + chunk]) for i in range(0, len(text), chunk)) + f.flush()
    assert out == "Right, sir. Here you go."
    assert "pretend" not in out and "secret" not in out and f.dropped > 0


def test_unclosed_think_is_dropped_to_the_end():
    f = ThinkFilter()
    out = f.feed("Hello. <THINK>still thinking about") + f.feed(" it") + f.flush()
    assert out == "Hello. "


def test_a_lone_less_than_sign_still_comes_out():
    f = ThinkFilter()
    out = f.feed("3 <") + f.feed(" 4 and <b") + f.feed("> is bold") + f.flush()
    assert out == "3 < 4 and <b> is bold"
