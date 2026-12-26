# Clanker mind: handoff

State of the Rust "mind" as of 2026-12-26. Read this before touching `rust/`.

## The goal

Clanker reads how a sentence lands as seven emotional coordinates (VADUGWI)
using deterministic, traceable math, with no machine learning. The mind
uses that same math to learn words and their weights from what it hears and
reads, and to answer in a way that moves the person back toward level.

## The agreed direction (owner, 2026-12-25: "make sure it doesnt sway")

The mind joins two halves. Check every change against these four points.

1. Each word holds its weights, its VADUGWI, and the engine's own classes and
   phase (`engine/word_classifier.py`, `engine/phase.py`). No other class list.
2. Clanker-LM's pre-brain design (`docs/CLANKER_LM.md` in that repository) is
   the model for meaning: who did what, and a question as a statement with one
   place open. Its hand-written grammar is not to be ported.
3. Learned weights propose the next words.
4. VADUGWI chooses between the drafts.

The worm mind is its own project for now. Clanker-LM is read-only from here.
`crates/mind/tests/direction.rs` fails if a piece of any sentence is written
to disk or if the classes differ from the engine's.

## Being changed now (2026-12-26)

The public site runs the voice of 2026-12-25 with a newer page. The voice in
this tree is newer and is NOT live: it has not met its goal yet. The goal,
the numbers so far and the work still open are in the GitHub issues.

- **Choosing.** A finished reply is chosen by `Composed::worth`, a sum of learned
  weights: how the whole of it answers (`Voice::answering`), how likely it was
  to be put together, what a tutor taught of its words (`Voice::taught`), how
  its words suit the feeling of the remark (`Voice::attuned`), how worn it is
  (`Voice::worn`), how many sentences it runs to, whether it asks something
  back, how its feeling suits, and where it leaves the listener. The weights
  were fitted on tutors' marks (`mind.rs`), each part of the lessons judged by
  what the rest taught.
- **Tutoring.** `examples/tutor.rs` reads lessons: a remark, then replies marked
  `* ` best, `+ ` good or `- ` bad, with the wrong words after a tab. Marks change
  three weights: a word, a join of two words, and a word of a reply after a
  word of the remark. No reply is stored. The marks came from language-model
  agents reading drafts; the judge that measures is another model.
- **Tones.** `tone.rs` keeps, for every word, the average VADUGWI of the remarks it
  answered and of the replies it drew. "Amazing" answers glad people and "tough"
  sad ones. Only valence is weighed so far.
- **Kinds.** `shape.rs` sorts words by the words beside them and counts which
  kinds follow which. It is used for sentence shape only, not for meaning.
- **Measuring.** A blind reader (a local language model, used only as an outside
  judge) says whether a reply fits. Final test sets are kept sealed; nothing is
  tuned on them.
- **Tried, and what came of it.** Hearing the same good example chats ten times
  over: no better, and it recites. A mind raised on games and stream chat as
  well: no better. Taking points only from words that go against the feeling: no
  gain; averaging over all words gains. Scoring drafts by all seven channels of the
  remarks their words usually answer: good news 71 to 85% fitting, bad news 74
  to 79%, insults 45 to 35%, all together 67.0 to 67.2% (cross-checked on 2,626
  judged drafts, chosen offline, so higher than live replies score). Using the
  turn before, or the mind's own last line, as further cues with the same ties:
  no gain beyond error (42% of 1,500 real replies picked out of ten).
- **Time words** ("day", "week", "yesterday") are reported as `TEMPORAL` but
  scored as before. Scored as `TEMPORAL` they set off the milestone structures:
  "first father's day without a dad" went from V 155 to 171.

Running it:

- `--log <folder>` keeps chats for 90 days for auditing, with a notice on the page.
- `--rate <folder>` lets the owner mark a reply good or bad and cross out words.
  Opening `/owner` by a name other than the first public one gives that browser
  the key. Ratings are saved in `ratings.jsonl`; they do not change weights yet.
- `space/snapshots.sh keep | list | back NAME` copies the mind and goes back to a
  copy. Run it daily from a timer. It checks a copy before using it.
- Every logged chat and rating carries `version` (a mark of the program and the
  engine files), `taught` (a mark of the taught mind) and the reply's number.
  Chats logged before 2026-12-26 08:16 UTC have none: they came from the
  2026-12-25 voice, taught `89b0583f`.
- `/about` and `/facts` give the size and the processor time measured. Update
  the page's list of sources whenever the taught data changes.

## Where the 2026-12-25 voice stood

The weights-only mind is live on the home server (container `clanker-mind`, port 7860).
Where the older sections below disagree with this one, this one is right.

- `memory/src/classes.rs` counts the engine's classes per word; `deeds.rs`
  ties who did what to what; `claims.rs` ties an owner, a thing and a value,
  one word each; `manner.rs` counts how people answer a feeling with a
  feeling; `voice.rs` holds word order and which words answer which.
- Word order is counted separately for sentences that ask and that tell, so
  "it is" and "is it" are known apart, with or without the question mark.
- It was taught 47,000 conversations (388,601 turns: SODA, PersonaChat) and
  five novels with `examples/teach.rs` (Pride and Prejudice, Great Expectations, A Tale of Two
  Cities, Heart of Darkness, Frankenstein). Only the taught `.words` file goes
  into the image. Teaching again: see `space/assemble.sh`.
- `examples/fit.rs` fits how the counts are weighed, by picking a person's
  real reply out of ten (chance 10%): 52% with the shipped `bland` of 0.9.
  `bland` of 1 scores higher (58%) but builds stubs; 0.9 was chosen by reading
  replies side by side, so it is a judgement and not a fit.
- Feeling chooses by steering, not by copying. Copying how people answer a
  feeling, on all seven scales and five different ways, picks the real reply
  only 14 to 16% of the time. But what a reply feels like does carry into the
  person's next turn (after a very sad remark: next valence 98 after a sad
  reply, 120 after a warm one; 143,857 runs, a correlation). So each draft is
  scored `fit + 0.1 suits + 0.3 steers`, where `steers` is how much nearer the
  aim it leaves them, scaled by how far off level they are. The aim is never
  below where they already are.
- A sentence is weighed as a whole (`Voice::sentence`, `Voice::belongs`): every
  word attends to every earlier pair of words in it, however far back, and a
  word that clashes with them costs the path (`Fluency.whole`). This is what
  stops two sentences running together. Told a real sentence from two joined
  at a shared pair, two words back picked the real one 51% of the time (a coin
  toss), earlier single words 60%, earlier pairs 65% (72% on questions).
  Listening harder to the more telling words added nothing.
- Only clashes count. Rewarding a good fit as well made it recite: 56 to 73% of its
  sentences of 5+ words were then exact ones it had heard. Penalties alone
  give 23 to 29%; people's own new replies are 23%. Check this whenever the
  scoring changes.
- The engine reads "it is what it is" as resigned (Intent 64) by its shape
  (`engine/force_flow.py`), not from a phrase list.

Known gaps:
- Replies are mostly short and sometimes wrong: insults get "Yes, I'm
  positive.", "My sister is a nurse" gets a garbled run-on.
- Verb forms are matched by shared opening letters, so "bought" does not
  answer "buy".
- Word order learned from a rare phrase can lead back through that phrase: 1
  of 20 longer trial replies matched a heard sentence.
- "I'm sorry" reads as sadness (V 32) in the engine, so steering undervalues
  comfort.
- Nothing yet decides what a reply is about before it is put together ("My
  mom is in the hospital" gets "Okay, mom."). This is the next thing to
  build: pick the words first, order them, then weigh the whole (owner,
  2026-12-25). A first try is in `~/clanker/exp/voice.plan.rs.txt` on the home server
  (`Voice::plan`; test with `about.py` beside it). Choosing the words works:
  "My dog died yesterday" gives sorry, dog, oh, happened. Keeping paths that
  say them and paying for each one took likeness to the real reply (400 unseen
  remarks, less the likeness to someone else's reply) from 8.2 to 10.1, but
  about as many replies read worse as better, and longer ones score higher,
  so it is not in. Ordering toward the chosen words is what is missing.
- Making a sentence pay in full for stopping in an odd place was tried and
  dropped: only 3% of its sentences are stubs, against 10% of people's.
- Intent is read but does not yet steer replies; the voice's feeling cue uses
  Valence only.

## Design rules (from the owner; do not drift from these)

- **Words are memories.** The target store is words, their weights, their
  VADUGWI, and weighted links between words. A link carries its own feeling.
  No sentence is ever stored, from books, datasets or chats: text is read,
  turned into weights, and thrown away.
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
- **One shared mind** (owner, 2026-12-25): a tie learned from one person alone
  may surface in replies to anyone. The page tells people to type nothing
  private.
- Deterministic and explainable throughout. Large tests, not small ones.

## What exists

| Compartment | Crate / file | What it does |
|---|---|---|
| Coordinates | `crates/vadugwi` | The 7-byte VADUGWI type |
| Dynamics | `crates/dynamics` | settle / express / receive / exact solver / contagion estimator; `Params::with_outlook` |
| Memory | `crates/memory` | Words and weights in one checksummed file (`CLKWTS05`) plus a small fresh one; word web, classes, claims, deeds, manner, voice, sorter |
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
python3.12 -m pytest engine/tests/ -q          # 342 passed, 2 xfailed
python3 benchmarks/full_barrage.py             # about 4 minutes

# rust (heavy: run niced; this machine is shared)
cd rust
RUST_TEST_THREADS=2 nice -n 19 cargo test -j4 --workspace
nice -n 19 cargo clippy --workspace --all-targets -- -D warnings

# the mind, locally
cargo run -p clanker-mind --bin clanker-mind -- /path/to/mind.words --repo .. --outlook full
```

Last full results (2026-12-25): all 12 test suites pass, clippy clean.
Engine benchmark identical before and after the flow change: ground truth
40/41, stress 271/275, crisis recall 49/51, false positives 0/75.

## Where it is deployed

the home server on the private network (port 7860), Docker container `clanker-mind`,
capped at 2 cores and 2 GB (uses about 400 MB), restarts on boot, data in
`~/clanker/data`, sources in `~/clanker/src`. It runs in `--public` mode (each
browser is its own person, book upload hidden). The version that stored
sentences is kept in `~/clanker/before` and as image `clanker-mind:before`.
Rebuild there with
`src/rust/space/assemble.sh ~/clanker/space ~/clanker/reading/read/m.words`,
then `docker build -t clanker-mind space` and re-run the container with
`SPACE_HOST` listing every host name it answers to.

Public since 2026-12-25 at `https://clanker.deucebucket.com`, open to anyone
(DeuceBucket's choice): a route on the existing `deucebucket-server`
Cloudflare tunnel to that server, plus a proxied CNAME. To
take it offline, remove that name from the tunnel and DNS. One address may
send 10 remarks in a burst and one more every 3 seconds; 64 connections are
served at once and each has 10 seconds to send its request. The mind as it
was before strangers could teach it is in `~/clanker/before-public`, the
server as it was is image `clanker-mind:private`. A Hugging Face Space was not created (the account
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
7. **Read more books.** Fourteen novels are in `datasets/gutenberg/`.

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
- The solver sometimes aims the ideal reply at a withdrawing Intent.
- `rust/tools/colab_tests.sh` is untested: the Colab CLI is installed but
  not signed in.
