# Clanker mind: handoff

State of the Rust "mind" as of 2026-12-25. Read this before touching `rust/`.

## The goal

Clanker reads how a sentence lands as seven emotional coordinates (VADUGWI)
using deterministic, traceable math, with no machine learning. The mind
uses that same math to learn words and their weights from what it hears and
reads, and to answer in a way that moves the person back toward level.

## Design rules (from the owner; do not drift from these)

- **Words are memories.** The target store is words, their weights, their
  VADUGWI, and weighted links between words. A link carries its own feeling.
  Stored sentences are a stopgap (see "Not done").
- **No hand-built gates.** No per-person walls, no special-case rules for
  particular words. Compartments form by weight: a word heavy enough tips
  into knowledge. A per-person voice wall and a hard-coded "secret" rule
  were built and removed on 2026-12-25 for this reason.
- **It learns by counting**: which words keep company (distributional
  semantics), which job a word does in a sentence, and the engine's
  actor → force → target math, with more than one subject (a person and an
  object).
- **Pre-weighted words are hand-picked first**, scored in the context of
  stories, then everything else is learned from context.
- Deterministic and explainable throughout. Large tests, not small ones.

## What exists

| Compartment | Crate / file | What it does |
|---|---|---|
| Coordinates | `crates/vadugwi` | The 7-byte VADUGWI type |
| Dynamics | `crates/dynamics` | settle / express / receive / exact solver / contagion estimator; `Params::with_outlook` |
| Memory | `crates/memory` | Checksummed log (`CLKMEM03`), word web, recall, people, voice, passages, sorter |
| Mind | `crates/mind` | The loop (`Mind::hear`, `read_book`), disposition, saved state, the engine reader |
| Server + page | `crates/mind/src/bin/clanker-mind.rs`, `crates/mind/ui/index.html` | Local or `--public` server and the live-trace page (desktop, fold, phone layouts) |
| Test kit | `crates/testkit` | Seeded generator for the large tests |

Pieces added on 2026-12-25:

- `memory/src/passages.rs`: books are cut into whole sentences (wrapped
  lines rejoined, Gutenberg header dropped, abbreviations respected).
  Frankenstein is 3,355 sentences, not 8,892 line fragments.
- `memory/src/tagger.rs`: the sorter. About 150 closed-class words are known
  outright; every other word is labelled by where it stands, and counted
  only when its spot leaves no doubt (`Kinds`). `MemoryStore::parse` and
  `could_be` expose it. The page shows each word's job under a message.
- `MemoryStore::links(word, mood, limit)`: each tie between two words has
  its own feeling, so a word leads to different places in different moods.
- `MemoryStore::understands` / `concepts`: a word tips into "understood"
  once 8 memories carry it (`web.rs` `TIP_WEIGHT`); only then are its ties
  followed when composing.
- The voice is one shared mixture of everything heard and read.
- Engine (`engine/force_flow.py`): a determiner-led noun phrase can be the
  actor and the target ("the wretch destroyed the cottage"). Pronoun
  sentences read exactly as before.

## How to run and test

The Python engine is the reader, so `--repo` must point at the folder that
contains `engine/`.

```bash
# engine
python3.12 -m pytest engine/tests/ -q          # 340 passed, 2 xfailed
python3 benchmarks/full_barrage.py             # about 4 minutes

# rust (heavy: run niced; this machine is shared)
cd rust
RUST_TEST_THREADS=2 nice -n 19 cargo test -j4 --workspace
nice -n 19 cargo clippy --workspace --all-targets -- -D warnings

# the mind, locally
cargo run -p clanker-mind --bin clanker-mind -- /path/to/mind.clkmem --repo .. --outlook full
```

Last full results (2026-12-25): all 12 test suites pass, clippy clean.
Engine benchmark identical before and after the flow change: ground truth
40/41, stress 271/275, crisis recall 49/51, false positives 0/75.

## Where it is deployed

the home server on the private network (port 7860), Docker container `clanker-mind`,
capped at 2 cores and 1 GB, restarts on boot, data in `~/clanker/data`,
sources in `~/clanker/src`. It runs in `--public` mode (each browser is its
own person, book upload hidden) and has read Frankenstein as fiction.
Rebuild there with `src/rust/space/assemble.sh ~/clanker/space`, then
`docker build -t clanker-mind space` and re-run the container. Nothing is
exposed to the internet. A Hugging Face Space was not created (the account
needs PRO for a Docker Space); `rust/space/` holds the bundle for one.

## Not done, in the order to do it

1. **Describers after feeling words.** "i feel alone and miserable" sorts
   *alone* as a thing and *miserable* as an action. The sorter expects
   describers only after is/was; feel, seem, look must be learned from
   counts, not listed.
2. **Sorting does not steer recall yet.** Each part should be its own
   branch: "remember" means recall, "times" means more than one, "log
   cabin" is searched as a pair.
3. **Kinds from roles.** Count which words fill the actor and target slots
   of which actions, so "wretch" becomes a person from use. Slot-neighbour
   similarity alone was tried on five novels: good for common words, noisy
   for rare ones, and it cannot tell "delight" from "anguish".
4. **Compose by filling frames** (someone, did something, to something)
   instead of chaining likely words. Composed sentences today are fluent
   nonsense.
5. **Hand-score the unweighted words.** The curated list covers 27% of
   Frankenstein's distinct content words (54% of running text). Missing:
   misery, fiend, delight, murderer, wretch, desire. Score from context,
   council-grade the ambiguous ones, never tune against the holdout sets.
6. **Feed learned feelings back into reading** for words that have tipped
   and have no hand weight.
7. **Drop stored sentences.** Events become word bundles with VADUGWI
   before and after. Only after 4, or the mind goes mute. Conversations
   then cannot be re-derived when the method improves; books can be re-read.
8. **Read more books.** Fourteen novels are in `datasets/gutenberg/`.

## Known problems

- Engine: names are invisible to the flow step (words are lowercased before
  it), so "Elizabeth loved the garden" still reads as the speaker acting.
  In "the fiend murdered my brother" the target is the speaker (via "my"),
  not the brother; changing that needs graded examples first.
- Engine: the log cabin question reads slightly negative (V=104) through a
  `PERSISTENT_ABSENCE` structure match.
- With the voice shared, a sentence composed for one person can contain
  words and short phrases another person typed. This is the owner's
  decision; the public-demo notice tells people to type nothing private.
  Whole remarks are still only recalled back to the person who said them.
- The server is single-threaded with no rate limiting. Fix both before any
  internet exposure.
- The solver sometimes aims the ideal reply at a withdrawing Intent.
- `rust/tools/colab_tests.sh` is untested: the Colab CLI is installed but
  not signed in.
