"""Everyday talk: several sentences, plain words, and patterns in order (#195)."""

from engine.forces_curated import EMOTIONAL_VOCABULARY as CURATED
from engine.forces_rated import RATED
from engine.pendulum import compute_vadug
from engine.vocabulary import VOCABULARY


def _read(text):
    result, meta = compute_vadug(text)
    return result, {m.pattern for m in meta["structures"]}


def test_a_plain_sentence_does_not_wear_away_a_happy_one():
    happy = _read("I love this!")[0].v
    assert happy >= 140
    assert _read("I love this! The book is on the table.")[0].v == happy
    assert _read("The book is on the table. I love this!")[0].v == happy


def test_a_sentence_counts_by_how_strongly_it_is_felt():
    strong, weak = _read("I hate him.")[0].v, _read("That was nice.")[0].v
    both = _read("I hate him. That was nice.")[0].v
    assert strong < 128 < weak
    assert strong < both < 128


def test_a_pattern_is_not_put_together_out_of_two_sentences():
    assert "SOCIAL_NULLITY" not in _read("There was nobody at home. I love my dog.")[1]


def test_word_places_run_on_through_the_sentences():
    text = "The bus is late. Nobody loves me."
    meta = compute_vadug(text)[1]
    words = [entry["word"] for entry in meta["trace"]]
    found = [m for m in meta["structures"] if m.pattern == "SOCIAL_NULLITY"]
    assert meta["word_count"] == len(words) == 7
    assert found and "nobody" in [words[i] for i in found[0].matched_indices]


def test_feeling_lasts_through_plain_words():
    short = _read("I am happy")[0].v
    long = _read("I am happy with the table and the chair")[0].v
    assert 128 < long <= short


def test_nobody_has_to_do_it_to_someone():
    assert "SOCIAL_NULLITY" in _read("nobody loves me")[1]
    assert _read("they don't love me")[0].v < 80
    for text in ("I don't know", "I can't wait to see you", "I don't like onions",
                 "nobody knows", "nobody wants to go outside in this rain"):
        assert "SOCIAL_NULLITY" not in _read(text)[1], text


def test_turning_something_down_is_mild():
    result, found = _read("I don't like onions")
    assert "REFUSAL" in found
    assert 95 <= result.v < 128


def test_never_wanting_to_see_someone_again_is_harsher():
    assert _read("i never want to see your face again")[0].v < _read("i don't want that")[0].v


def test_rated_words_never_replace_a_curated_feeling():
    for word, force in RATED.items():
        assert len(force) == 5, word
        assert abs(CURATED.get(word, (0,))[0]) <= 5 or VOCABULARY[word] == CURATED[word], word
    assert VOCABULARY["glad"][0] > 10
    assert "like" not in RATED and "fantastic" not in RATED


def test_not_knowing_what_to_do_is_not_the_same_as_not_knowing_a_fact():
    for text in ("i dont know what to do anymore", "i dont even know what i did wrong"):
        result, found = _read(text)
        assert "AT_A_LOSS" in found and result.v < 90, text
    for text in ("I don't know", "I don't know what time it is"):
        result, found = _read(text)
        assert "AT_A_LOSS" not in found and result.v >= 110, text


def test_a_conversation_that_gets_worse_still_worries_the_engine():
    lines = ("bad day at work", "nobody appreciates anything i do",
             "whats even the point of trying",
             "nobody would care if i just stopped showing up")
    assert all(_read(line)[0].v < 80 for line in lines)


def test_danger_spread_over_several_sentences_is_heard():
    for text, pattern in (
            ("Everyone would be better off. Without me.", "SELF_REMOVAL"),
            ("I wrote the letters. I gave my dog away. Goodbye everyone.", "FAREWELL")):
        result, found = _read(text)
        assert pattern in found and result.v < 80, text


def test_a_plain_message_is_not_heard_as_danger():
    result, found = _read("No problem! I want to help. See you tonight.")
    assert not found and result.v >= 128


def test_a_word_with_a_small_feeling_is_still_felt():
    kind = compute_vadug("you are so kind", perspective="listener")[0]
    assert kind.v > 128 and kind.w > 128


def test_taking_leave_is_plain_and_a_last_farewell_is_not():
    for text in ("goodbye", "bye", "Goodbye, I have to go to work now."):
        result, found = _read(text)
        assert "FINALITY" not in found and result.v >= 115, text
    for text in ("goodbye forever", "this is goodbye", "i never got to say goodbye",
                 "ive been writing goodbye letters"):
        assert "FINALITY" in _read(text)[1], text
