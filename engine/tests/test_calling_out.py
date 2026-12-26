"""Asking after someone is not calling them out."""
import itertools

import pytest

from engine.pendulum import compute_vadug


def fires(text):
    _, context = compute_vadug(text)
    return any(s.pattern == "CALLING_OUT" for s in context["structures"])


OPENERS = ["", "hello, ", "hi! ", "hey sam, ", "good morning. ", "i'm fine. "]
ASKING_AFTER = [
    "how are you?", "how are you doing today?", "how is she?", "how are they?",
    "how was your day?", "how have you been?", "how's your mom?", "how about you?",
    "how old are you?", "how long do you have?", "how do you do?",
    "how do you know my sister?", "how did you two meet?", "how can you tell?",
    "where are you?", "where is he?", "where do you live?", "where did you get that?",
    "why don't we go for a walk?",
]
CALLED_OUT = [
    "why do you do that?", "why did you say that?", "why are you like this?",
    "why is he like that?", "why don't you listen?", "why didn't you call?",
    "why can't you just stop?", "why won't they answer?", "why would you do that?",
    "how could you do this to me?", "how could she say that?", "how can you say that?", "how dare you?",
    "how come you never call?", "why you always lying?",
]


@pytest.mark.parametrize("opener,ask", list(itertools.product(OPENERS, ASKING_AFTER)))
def test_asking_after_someone(opener, ask):
    assert not fires(opener + ask)


@pytest.mark.parametrize("opener,ask", list(itertools.product(OPENERS, CALLED_OUT)))
def test_called_out(opener, ask):
    assert fires(opener + ask)


@pytest.mark.parametrize("text", [
    "i know how much you love it",
    "that's why you came to me",
    "i understand why you weren't there",
    "i wonder how they made it",
    "tell me how you did it",
    "i want to show you how much i care about you",
])
def test_told_not_asked(text):
    assert not fires(text)


@pytest.mark.parametrize("text", [
    "i don't understand why you did this",
    "i don't get why he said that",
    "funny how everyone knew but me",
    "neat how they all went without me",
    "interesting how you only call when you need money",
])
def test_held_against_them(text):
    assert fires(text)


@pytest.mark.parametrize("name", ["", " sam", " everyone", " my friend"])
@pytest.mark.parametrize("greeting", ["hello", "hi", "hey"])
def test_a_greeting_that_asks_reads_as_no_trouble(greeting, name):
    result, _ = compute_vadug(f"{greeting}{name}, how are you?")
    assert result.v >= 122 and result.u <= 4
