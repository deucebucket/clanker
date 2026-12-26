"""Who "you" is depends on who is reading.

To the one spoken to, "you" is the self, and "I" is someone else. A third
person is someone else to both. Read from outside, neither is the reader.
"""

import pytest

from engine.pendulum import compute_vadug


def read(text, perspective):
    return compute_vadug(text, perspective=perspective)[0]


def roles(text, perspective):
    _, context = compute_vadug(text, perspective=perspective)
    return {t["word"].lower(): t["role"] for t in context["trace"]}


@pytest.mark.parametrize("word", ["you", "your", "yourself"])
def test_you_is_the_one_spoken_to(word):
    text = f"I saw {word} there"
    assert roles(text, "speaker")[word] == "OTHER_REF"
    assert roles(text, "listener")[word] == "SELF_REF"
    assert roles(text, "listener")["i"] == "OTHER_REF"


@pytest.mark.parametrize("who", ["he", "she", "they"])
def test_a_third_person_is_never_the_one_spoken_to(who):
    text = f"{who} saw me there"
    assert roles(text, "listener")[who] == "OTHER_REF"


@pytest.mark.parametrize("insult", ["useless", "stupid", "worthless", "pathetic"])
def test_an_insult_costs_worth_only_to_the_one_it_is_aimed_at(insult):
    at_me = read(f"you are {insult}", "listener").w
    assert at_me < 100
    assert at_me < read(f"you are {insult}", "speaker").w
    assert at_me < read(f"he is {insult}", "listener").w
    assert at_me < read(f"I am {insult}", "listener").w


@pytest.mark.parametrize("thing", ["spaghetti", "music", "dogs", "rain"])
def test_being_asked_what_one_likes_is_no_reproach(thing):
    assert read(f"do you like {thing}?", "listener").v >= 125


def test_the_speaker_stays_the_usual_reader():
    for text in ("you are useless", "I am so sad today", "do you like dogs?"):
        assert compute_vadug(text)[0] == read(text, "speaker")


SAME = [
    ("you're useless", "youre useless"),
    ("you've ruined everything", "youve ruined everything"),
    ("he's an idiot", "hes an idiot"),
    ("they're so kind", "theyre so kind"),
]


@pytest.mark.parametrize("written, bare", SAME)
@pytest.mark.parametrize("perspective", ["speaker", "listener"])
def test_an_apostrophe_changes_nobody(written, bare, perspective):
    assert read(written, perspective) == read(bare, perspective)


@pytest.mark.parametrize("text", ["I'm so sad", "you're useless", "I can't do this"])
def test_a_phone_apostrophe_is_an_apostrophe(text):
    for perspective in ("speaker", "listener"):
        assert read(text.replace("'", "\u2019"), perspective) == read(text, perspective)


@pytest.mark.parametrize("command", ["shut up", "get out"])
def test_a_command_lands_on_the_one_it_is_given_to(command):
    _, said = compute_vadug(command)
    _, heard = compute_vadug(command, perspective="listener")
    assert said["force_flow"].target_role == "OTHER_REF"
    assert heard["force_flow"].target_role == "SELF_REF"


def patterns(text, perspective="speaker"):
    _, context = compute_vadug(text, perspective=perspective)
    return {s.pattern for s in context["structures"]}


@pytest.mark.parametrize("question", [
    "do you like spaghetti?", "do you want some tea?", "do they think it works?",
    "are you okay?", "am I okay?", "is she okay?",
])
@pytest.mark.parametrize("perspective", ["speaker", "listener"])
def test_a_plain_question_is_not_resignation(question, perspective):
    assert "PASSIVE_RESIGNATION" not in patterns(question, perspective)


@pytest.mark.parametrize("text", [
    "do what you want", "do whatever you like", "whatever you say", "I'm fine",
])
def test_giving_in_is_still_resignation(text):
    assert "PASSIVE_RESIGNATION" in patterns(text)
