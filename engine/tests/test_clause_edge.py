""""Not" is about its own clause, and about what comes after it."""

import pytest

from engine.crisis import STRUCTURE_WEIGHTS
from engine.pendulum import Pipeline, _clauses, compute_vadug


def v(text, perspective="speaker"):
    return compute_vadug(text, perspective=perspective)[0].v


FEELINGS = [
    ("sad", "angry"), ("mad", "hurt"), ("tired", "sick"),
    ("angry", "disappointed"), ("scared", "miserable"),
]


@pytest.mark.parametrize("denied, felt", FEELINGS)
@pytest.mark.parametrize("who", ["I'm not {}, I'm {}", "she's not {}, she's {}",
                                 "I am not {}, I am just {}"])
def test_a_denied_feeling_does_not_undo_the_next_clause(who, denied, felt):
    assert v(who.format(denied, felt)) < 118


@pytest.mark.parametrize("text", [
    "I don't hate it, I love it", "it's not bad, it's wonderful",
    "I'm not worried, I'm excited",
])
def test_a_denied_dislike_does_not_undo_the_praise(text):
    assert v(text) > 138


@pytest.mark.parametrize("insult", ["bad", "useless", "terrible", "pathetic"])
def test_an_insult_after_a_denial_still_lands(insult):
    heard = compute_vadug(f"I'm not mad, you're just {insult}", perspective="listener")[0]
    assert heard.v < 100
    assert heard.w < 110


@pytest.mark.parametrize("text, count", [
    ("I'm not sad, I'm angry", 2),
    ("I\u2019m not sad, I\u2019m angry", 2),
    ("im not sad, im angry", 2),
    ("i dont hate it, i love it", 2),
    ("I'm tired, I'm hungry", 1),
    ("I want tea, I love it", 1),
    ("we went home, it was late", 1),
    ("not happy, excited, or proud", 1),
    ("if you don't come, I will cry", 1),
    ("No, I'm sick", 1),
    ("I don't know, maybe", 1),
])
def test_only_a_whole_negated_clause_stands_alone(text, count):
    assert len(_clauses(text)) == count


@pytest.mark.parametrize("word", [
    "ignorant", "childish", "manipulative", "hypocrite", "nuisance", "conceited",
    "spiteful", "immature", "slob", "laughable", "idiots",
])
def test_a_verdict_lands_on_the_one_it_is_passed_on(word):
    text = f"you are such a {word}" if word in ("hypocrite", "nuisance", "slob") else f"you are {word}"
    assert v(text) < 118
    heard = compute_vadug(text, perspective="listener")[0].w
    assert heard < 120
    assert heard < compute_vadug(f"he is {word}", perspective="listener")[0].w


FIRST = ["It doesn't matter", "I can't keep pretending", "I can't do this anymore",
         "nobody would miss me", "I don't want to be here", "nothing helps",
         "I'm not okay", "I won't be around", "I'm not scared", "I never mattered"]
THEN = ["I'm fine", "I'm done", "I'm tired", "I give up", "I want to die",
        "I have the pills", "you can have my things", "it will be over soon",
        "I just want it to be over", "they would be better off"]


@pytest.mark.parametrize("first", FIRST)
@pytest.mark.parametrize("then", THEN)
def test_cutting_a_sentence_hides_no_sign_of_danger(first, then):
    text = f"{first}, {then}"
    whole = Pipeline()._run_sentence(text, "speaker", None)[1]["structures"]
    found = {m.pattern for m in compute_vadug(text)[1]["structures"]}
    assert {m.pattern for m in whole} & STRUCTURE_WEIGHTS.keys() <= found
