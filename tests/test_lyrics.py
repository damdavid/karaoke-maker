from karaoke_maker.alignment import restore_marks
from karaoke_maker.lyrics import Line, Word, clean, is_lrc, parse_lrc, tidy, to_lrc


def test_clean_drops_section_tags_and_blank_lines():
    assert clean("[Verse 1]\nHello  there\n\n[Chorus] Sing it\n") == "Hello there\nSing it"


def test_clean_joins_loose_punctuation():
    assert clean("Fall , fall, falling !\n...wait") == "Fall, fall, falling!\n...wait"


def test_section_tags_do_not_make_an_lrc():
    assert not is_lrc("[Chorus]\nLa la")
    assert is_lrc("[ti:Song]\n[00:01.00]La la")


def test_word_times_survive_a_round_trip_including_pauses():
    lines = [Line([Word(1, 1.5, "One"), Word(2, 2.25, "two")]), Line([Word(61.07, 62, "three")])]
    back = parse_lrc(to_lrc(lines))
    assert [[(w.start, w.end, w.text) for w in line.words] for line in back] == [[(1, 1.5, "One"), (2, 2.25, "two")], [(61.07, 62, "three")]]


def test_line_timed_lrc_spreads_words_but_not_over_a_long_break():
    first, second = parse_lrc("[00:10.00]one two\n[00:40.00]three")
    assert first.start == 10 and first.end == 16
    assert first.words[0].end == first.words[1].start
    assert second.end == 44


def test_repeated_line_tags_and_blank_lines():
    assert [line.start for line in parse_lrc("[00:20.00][00:05.00]hey\n[00:08.00]")] == [5, 20]


def test_tidy_marks_backing_words_and_repairs_bad_times():
    (line,) = tidy([Line([Word(1, 2, "a"), Word(0.5, 900, "(b"), Word(3, 4, "c)"), Word(99, 120, "d")]), Line([])], duration=100)
    assert [w.voice for w in line.words] == ["", "backing", "backing", ""]
    assert (line.words[1].start, line.words[1].end) == (1, 3)
    assert line.end <= 100


def test_marks_survive_a_round_trip_and_braces_are_not_shown():
    (line,) = parse_lrc("[00:01.00]<00:01.00>{Hold <00:02.00>on} <00:03.00>({hold} <00:04.00>on) <00:05.00>now <00:06.00>")
    assert [w.voice for w in line.words] == ["lead", "lead", "lead", "backing", ""]
    assert [w.shown for w in line.words] == ["Hold", "on", "(hold", "on)", "now"]
    assert [w.voice for w in parse_lrc(to_lrc([line]))[0].words] == [w.voice for w in line.words]


def test_marks_are_put_back_after_timing():
    lines = [[Word(1, 2, "Hold"), Word(2, 3, "on")], [Word(3, 4, "mid"), Word(4, 5, "-air")], [Word(5, 6, "now")]]
    restore_marks(lines, "Hold {on}\n{mid-air}\nnow")
    assert [[w.text for w in words] for words in lines] == [["Hold", "{on}"], ["{mid", "-air}"], ["now"]]
