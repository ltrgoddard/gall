# Ideas past the byte floor

A brainstorm of 4 December 2026 for more speed on the 24 GB M2 Air,
and what each idea gave when it was built or measured on 4 and 5
December. Each estimate is derived from the figures in
[limits](LIMITS.md), [speculative decoding](DRAFT.md) and
[a fixed output format](FORMAT.md).

The floor in limits is 33 ms for one token that reads 2.9 GB once. The
ideas below do not lower that read. They get more tokens from one read,
need fewer tokens for the same work, or skip the read.

| Idea | Estimate | Outcome |
| --- | --- | --- |
| Eight streams on one read | 59 tokens/s summed, against 25 | not tried |
| Answers from past turns | a hit costs prefill, not decode | built: a copy source, 3.20 tokens a round against 2.33 on reworded questions |
| Known tokens of a tool turn | 24 forced tokens a call | 4 template tokens fed ahead; forced tokens save nothing |
| Longer passes for certain drafts | 9 ms a row | built, off: 13 rows cost what 8 do a token, 128 rows need 87 kept |
| Drafts from hidden-state lookup | more rows kept a pass | not tried |
| The agent runs ahead of the shell | the wait for each tool | ruled out: 1 of 36 results is empty |
| Stored rows for files | 65 MB read against 14 s of prefill | feasible by the code, not built |
| Tool output as an image | prefill, by tokens per image | ruled out on recall |
| Skimmed rows | prefill 2-3 times faster | 9-14% faster for 3 mismatches in 64, off |
| Handles in place of copies | 82.6% fewer tokens on a code edit | not tried |
| Short prompt tails | 300 ms a pass | built for 16 tokens or fewer; the cost above is tile arithmetic |
| Block 0 by token id | one block's projections | exact, 0.2 ms a token, on branch `block0` |
| Columns the activation zeroed | part of 16.1 ms | ruled out: 63 zeros of 42.5 M |
| One dispatch a token | up to 3 ms of 40 | ruled out: 0.2 ms at most |
| Head beside the next token | up to 3.6 ms | ruled out: the bus is full |
| A head over allowed tokens | 1.8 ms of 40 | built, `--ascii`: 1.83 ms a step, 3.82 ms an 8-row pass |

## All of it together

On 5 December 2026, with no other program on the GPU, `tools/turns.py`
ran live twice on the build before this work (6f9f371) and twice on all
of the above, in turn. The two builds write different answers after the
first turns, so their commands and tool results differ and seconds a
turn do not compare: 5.32 and 5.38 before, 5.64 and 5.68 after, with
2,476 and 2,992 new prompt tokens in the code task. By token the builds
are level:

| | Before | After |
| --- | ---: | ---: |
| Decode, duckdb task, ms a token | 32.7, 36.8 | 35.5, 35.9 |
| Decode, code task, ms a token | 36.2, 34.2 | 35.7, 35.8 |
| Prefill, code task, ms a new token | 12.1, 11.3 | 10.7, 10.8 |
| First token, 3 new tokens, s | 0.36 | 0.13 |
| First token, 8-12 new tokens, s | 0.62 | 0.25 |
| `tools/calls.py` write, edit, bash, tokens/s | 37.5, 32.0, 29.5 | 36.3, 33.2, 29.3 |

The gains that agents reported on a shared GPU (6.35 to 5.86 s a turn
on a replay) did not hold on a quiet one. What holds is the first token
of a short tail and the head under `--ascii` (a replay at 5.55 s a turn
against 5.80 without it, one run). Both builds pass `gall check` with 0
mismatches on `ref/short` and `ref/2k`. The limit is the same in
prefill and in passes: with several rows on one read the expert tiles
are bound by dequantization, so more rows a pass do not cost less.

## More tokens from one read

### Eight streams on one read

An 8-row pass takes 135 ms, and rows 5-8 cost about 10 ms each. Drafts
fill those rows with guesses about one sequence, and prose keeps few.
Fill them with eight sequences that fork from one prefix: each row is
then a real token, and the sum is 59 tokens/s. The key-value rings fork
by copy on write from a snapshot.

The agent must have work that divides. Examples: a summary of each of
eight files, eight candidate commands with a vote, each hunk of an edit,
each field of a structured answer. The runner gives each row a
different forced first line.

Rule out: independent rows share fewer experts than draft rows (29.5
distinct at 8 rows now). Measure distinct experts and pass time with
eight unrelated prompts. The dense attention read is shared in every
case.

### Answers from past turns

At temperature 0 the model is a function of its context. Keep a trie
from context hash to the continuation. An exact hit returns stored
text with no decode. A near hit (the same task, a changed path) gives a
draft of 64+ rows, which verifies at the prefill rate of 9 ms a row
(limits, long copies). Copy drafts read only the context; this reads
every transcript on the machine, the working tree, and shell history
through one suffix array.

Rule out: `tools/runs.py` over two sessions of one task, for the share
of output tokens in runs of 64+ against the other session.

Measured 4 December 2026 with `tools/turns.py --record`: session A is
the recorded db and code tasks, session B the same tasks with each
question reworded (`scratch/variant.py`, not committed). The prompt for
`runs.py` is B's own inputs (system, user and tool messages), then A's
whole transcript before them. The output is B's text and call
arguments, joined.

| task | B's tokens out | runs of 16+, own inputs | with A | runs of 64+ |
| --- | ---: | ---: | ---: | ---: |
| db | 902 | 0.0% | 49.8% | 0.0% |
| code | 1,497 | 7.3% | 17.8% | 0.0% |

No output token is in a run of 64+ against the other session, so the
long-draft case does not occur at this size. Runs of 16-63 do: half of
the db output repeats the SQL of the past session, in runs of 16+ that
the copy drafts (7 rows a pass) can already use when the past session
is in their search text. The code session took another path after the
second question (21 turns against 13), and only 17.8% repeats. An exact
hit needs an equal context, and a reworded question changes it. The
gain is then a copy source wider than the context, not answers without
decode.

Built 5 December 2026 (`src/memo.rs`): each answer is kept under a hash
of its prompt, the newest 256 in `~/.cache/gall/memo`. At temperature 0
the answer to an equal prompt is the draft, and every answer kept is a
copy source: by 12 tokens in text, and by the last 24 or 12 bytes inside
a call. The figures below are `tools/turns.py --replay b1.json`, one run
each, with server drafts cut to 7 (see the next idea). The GPU was shared,
so rounds (a serial step or a pass) are firm and times are not.

- Same task again, with the answers of one live run of the db task kept:
  3.25 tokens a round against 2.85 (2,200 and 2,087 tokens). Turn 1 had
  an exact hit: 104 tokens in 15 rounds against 51.
- Reworded questions (the db task live, three of four questions
  reworded, with and without the answers of the runs above kept): the
  same 975 tokens in 305 rounds against 419 (3.20 tokens a round against
  2.33). Rows kept were 670 of 870 against 556 of 690. Decode took 41.4
  ms a token against 39.2, with serial steps of 56.6 ms against 50.1 ms
  under the load of that hour (0.73 and 0.78 of a step).
- An equal prompt can hold a stale answer. The kept answer came from a
  run with other rounding, so the turn-2 draft broke at token 8. The
  controller then stepped 25 tokens serially: 59 tokens in 32 rounds
  against 20.
- With drafts of the whole answer (not cut to 7), the exact hits of a
  second run of my bash session went slower (171 tokens, 30 of 32 rows
  kept against 135 of 164). `Dr::next` takes a copy only while it is
  longer than what is left of the last one, so the rest of a long draft
  goes to serial steps.

### Known tokens of a tool turn

The server's side of a short bash turn, measured 4-5 December 2026 with
8-turn sessions (`duckdb ... -c "..."` calls with an optional
`description`, canned results; one run each), the `b1.json` replay above,
and a per-token trace (not committed).

- Forced tokens. A call has 20 tokens from `<|content_invoke_tool_json|>`
  to the `:"` of the first required key, and 4 in `"}}<|end_message|>`.
  In every call of these runs, the next request's prompt reused the whole
  generated answer. So the generated tokens equal the template's tokens,
  and at each forced position the model's first choice was the canonical
  token. As drafts at 0.99, all of them were kept. Feeding them as known
  tokens would save nothing with 8-row passes: they are already rows of
  passes that keep every row. Their cost is the count of passes: 3-4
  passes of about 185 ms for the opening, 0.6-0.75 s a call.
- The opening in the prompt (`tool_choice` by name, one tool): built and
  removed. The 8 answers were the same text, and 41 tokens a call fell
  to 20. The first token rose from 0.64-0.72 s to 0.93-1.38 s, because
  the new prompt tail grew from 19 to 36 tokens and a prefill pass costs
  about 0.5 s fixed. Wall time a turn went from 1.5-1.9 s to 1.6-2.7 s.
- Feeding ahead: built. After `tool_calls`, while the client runs the
  tool, the server feeds
  `<|content_model_end_sampling|><|message_tool|>NAME<|content_text|>`
  (4 tokens). First token on turns 2-5 of the bash session (same inputs):
  1.12, 4.31, 1.60 and 2.13 s before; 0.94, 3.66, 1.42 and 1.32 s after.
  Those rows now come from 1-row passes, not the prompt's batch, so their
  rounding changes: the greedy text parted at turn 6 of the bash session.
- Reuse: the next prompt reused every generated token in all turns, with
  text before a call and with 3 parallel calls. One case does not: with
  effort `none` the answer opens a text block, and an empty one before a
  call is not in the template's rendering (seen on `--dummy`, not fixed).
- The snapshot write is on a turn's path only for a session's first
  request (a system region of 512+ tokens) or a branch from a stored
  prefix. At park it took 0.15-0.34 s here.
- Drafts from earlier calls: built. After the forced tokens, the rest of
  an earlier call, found by the last 24 or 12 bytes of the call so far
  in the prompt or in past answers, is drafted to its
  `<|end_message|>`. This covers the command prefix, the `\"` and `\n`
  escapes, and the optional keys that the last call had. A string falls
  back to the copy from the prompt's text when fewer than 24 bytes
  matched. Bash session, turn 2 (3 calls, 161 tokens): 49 rounds in the
  calls before, 29 after. Turn 3: 31 and 24. `b1.json` replay: 2.69
  tokens a round before, 2.85 after; rows kept 1,254 of 1,474 against
  1,347 of 1,643. Decode took 38.6 and 36.8 ms a token, against serial
  steps of 54.1 and 52.4 ms in the same runs. With all of these changes,
  6 of the 21 replayed answers differ from the recording, all at near
  ties, against 0 of 21 for the build before.
- The rest of a word from the prompt (`cou` to `ntry`): built and
  removed. 13 of 39 such short drafts held.
- What is left: SQL that is new to the session gets only dspark's
  drafts, at about 3 tokens a pass. The wrapper waits for passes longer
  than 8 rows. Server drafts are cut to 7 until `Dr::next` keeps what is
  left of a copy.

### Longer passes for certain drafts

Built on 4-5 December 2026 (`src/dr.rs`, `dr.metal`, `drm.metal`; 13
activation rows in `model.rs`; `Model::verify` in `pf.rs`). All runs
were taken with other agents on the GPU, so the ms below are loaded
figures. The 8-row pass took 157-184 ms in these runs, against 136 ms
on a quiet machine.

Passes of 9-13 rows. `uni` has a fourth class for slabs of 9 or more
uses. `x_<fmt>_w` takes two tiles of inputs against each decode, at 8
weight rows a threadgroup, because 16 rows spilled (9 rows took 415 ms).
`--drift` hashes of 2 and 8 rows are unchanged (`b8bcd493f6943ecd`,
`0f1092e8849fdb57`). 9 and 13 rows show logit differences and KL of the
same order as 8 rows (13 rows: KL 9.3e-4, 6.5e-4, 3.8e-4 and 1.9e-3 by
100 tokens). `--tv` at short context gave 8 rows 177.6 ms, 9 rows 217.5,
10 rows 240.1, 11 rows 252.0, 12 rows 267.8 and 13 rows 282.5. At 3,642
tokens of context, 8 rows took 192 ms and 13 rows took 319 ms. So a
token costs the same at 13 rows as at 8. `PROF=1` at 1,500 tokens,
8 rows against 13 rows: kernels 155 against 224 ms. The 69 ms more are
the dense matrices (+10), the 9+-use expert tiles (+14, at 13 rows many
experts have 9 or more uses), `score` and `gather` (+9) and the small
operations (+4). Dense matrices as two class-3 dispatches were slower
(9 rows 225 ms). The cost table in `Spec` now runs to 13 rows (166-216
ms), so the plan takes rows 9-13 only when they pay.

Long drafts at prefill cost. `Dr::long` verifies an anchor and 15-127
drafts in one prefill-shaped pass at f32 tiles. The pass gives each row's
greedy id (head on prefill tiles, `lmax`) and keeps every row's conv
inputs, so `ring` puts back the 16 rows before any kept position. A
mismatch row's logits come from the same pass (`Dr::logits(m, ROWS +
i)`). `--drift 16`, `32` and `33` give the same bits
(`28f3f472a0f71dcf`); 33 keeps half of each pass, so the rings are put
back from its middle. Those passes are as near to serial decode as
8-row passes (KL 9.4e-4, 1.1e-3, 1.3e-4 and 2.2e-3 by 100 tokens).

Cost of a long pass (`--tv` at short context, three builds, in the
same runs as 8 rows at 164-178 ms): 16 rows 634-652 ms, 32 rows 831-853,
64 rows 1,193-1,240, 128 rows 1,758-2,133. Measured against the 8-row
pass of each run, a 128-row pass pays only when 87 or more of its rows
hold. A 64-row pass needs 58 or more, and 16- and 32-row passes do not
pay at all.

In the server, a plan that trusted the learned acceptance bins chose 11
long passes in the file write. They held 0, 1, 7, 21, 27, 47, 47, 63, 86,
92 and 115 rows of 30-128. A run of hits lifts a bin, and a copy then
breaks at a rename. So a long pass is now taken only for drafts that
their maker marks 0.995 or more (bin 12 of `Spec::q`). The server marks
none today, so long passes do not run. They also do not run under
`Model::head` (`--ascii`), whose argmax the long head does not apply.

What the end-to-end figures moved. With 127-token copies, the plan
refused 0.99 copies when dspark's rate was high, and then took a serial
step. In the write, 165 rounds were serial steps with a 0.99 copy in
hand. Such a copy now gives way to a dspark draft. One round each of
`tools/calls.py`, the new build against main (553cc9c), interleaved:

| Request | main | new | main | new |
| --- | ---: | ---: | ---: | ---: |
| write, tokens/s | 38.1 | 40.3 | 34.5 | 36.1 |
| its rows kept, of verified | 706 of 837 | 749 of 777 | 706 of 837 | 749 of 777 |
| edit, tokens/s | 37.4 | 36.3 | 35.1 | 28.4 |
| bash, tokens/s | 31.4 | 30.7 | 29.7 | 25.7 |

`tools/turns.py --replay b1.json`, one run each: 6.35 s a turn against
5.86. The duckdb turns took 39.9 ms a token (1,084 tokens) against 35.5
(962 tokens), and the code turns 34.1 against 33.5. Rows kept were 631
of 760 (db) and 744 of 878 (code) against 615 of 728 and 738 of 882.
The outputs differ in places, as drafted output does after 100-300
tokens, so the token counts differ. The edit's second round is the
only large fall. With one run each on a loaded GPU, the edit and bash
figures are not resolved.

Ruled out:

- `score` and `gather` for 4 rows a threadgroup, with each key read once
  for them. That is the 9 ms above, and more at depth. The change moved
  the hashes of 2- and 8-row passes (`ceee0a2cf387e605`,
  `683a6952cf5ed9a6`) although its arithmetic is that of the one-row
  kernels, and a 2-row pass took 67.4 ms against 63.8. It is not on
  this branch.

### Drafts from hidden-state lookup

Each verified token is a free label: the block 7 state and the tokens
that followed. Hash the state (sign bits of a random projection) into a
table of continuations. A lookup costs nothing on the GPU and can
return a long draft where dspark returns 7 tokens. The same labels can
train dspark on idle time, so acceptance rises with use on this
machine.

Rule out: nearest-neighbour acceptance by slot on held-out transcripts,
against dspark's 0.89 code and 0.61 prose.

### The agent runs ahead of the shell

Most commands return nothing or a known shape (`git add`, `mkdir`,
`cd`). While the tool runs, decode the reply to the predicted output.
If the real output matches, the reply is ready; if not, roll back, as a
rejected draft does. Commands with side effects wait in a queue until
the turn before them is confirmed. The prediction can also be prefilled
in the same pass as the command's own last rows.

Rule out: the share of tool results in `tools/long.py` transcripts that
a rule predicts byte for byte.

Measured 4 December 2026 on real tool results, not `long.py` (its tool
results are fixed files): 36 results from three `tools/turns.py`
sessions (db and code, two wordings). One result is empty (3%), a
`grep -l` with no match. A rule that predicts empty output for writes
(`sed -i`, `mkdir`, `mv`, `cp`, `rm`, `touch`, `cd`, a `>` redirect)
fires on 3 commands and is right on none: the agent chains a check to
each write (`sed -i ... && grep -n ...`, a heredoc and then `cat`), and
one `sed` failed with an error. Of the 8 duckdb results, the box header
(the first 4 lines, at best predictable from the column names in the
SQL) is 29% of the characters; the rest are values. In 36 tool turns,
no result was predicted whole, and the tool itself ran for 0.01-0.12 s
(median 0.04-0.06 s a session), so the wait to hide is small. Ruled
out for this agent style.

## Fewer tokens to read

### Stored rows for files

Attention uses relative position (`rel`), so the rows of a span do not
hold its absolute place. Prefill each file once alone, and store its
rows under a content hash: 33 KB a token, so 65 MB for 2,000 tokens,
against 14 s of prefill at 7.2 ms a row. When a tool returns that
content, map the rows into the ring. The span never attended to the
turn before it, so this is lossy; a few exact rows after the span let
the model join it to the context. Rows can also stay out of the ring
until an int8 key probe scores them.

Rule out: `gall check` kl and mismatches on `ref/2k` with one span
replaced by rows computed alone.

Read on 5 December 2026, not built. The rows can move. `post` in
`pf.metal` (and its step twin) stores k and v without a rotation; the
position enters only through the query scale `tau` (log of the query's
position), the `rel` bias for distances under 1,024 (from the query's
`rel` and the distance, at attention time), and the slot of a row (pos
in the full layers, pos % 2048 in the window). So a span's rows copy
into new slots and score as rows computed there would, given the same
values. Three things do not come along: the conv taps of the span's
first 3 rows (they read the 3 rows before the span), the int8 copy of
the keys (`pack` rebuilds it from the f16 rows, as after a restore),
and the drafter's context for the span (as after `Dr::forget`). The
loss is the span's values: computed alone, they never saw the
conversation. A copy of 33 KB a row is about 1.3 ms for 2,000 rows
against about 14 s of prefill. Feasible; the `gall check` above is
still the test, and it needs a way to compute one span alone.

### Tool output as an image

The model reads images. Render a log or listing as a bitmap in a small
fixed font and prefill it through the vision path. If a page of 2,000
text tokens costs a few hundred image rows, prefill falls by that
ratio. Paths and numbers must survive, so test exact recall of a line.

Ruled out on 5 December 2026: no density saves time with recall that an
agent can trust. Not built into the server.

`src/page.rs` draws text in Menlo (CoreText, gray, a fixed cell grid,
long lines wrapped) and the server encodes an image url
`text:SPEC\nTEXT` as that page (`gall page SPEC FILE OUT.pgm` writes the
pixels). `tools/pages.py` asks 24 questions with exact answers about four
tool results (a duckdb box table with 12-digit numbers, 16-digit hex,
snake_case names and paths; 40 lines of `ls -l`; 80 lines of Rust; a
`cargo build -v` log with a 1,149-character line), at temperature 0 with
reasoning off. The material is 5,211 text tokens. Rows are the prompt
rows of the four tool turns; SPEC is font size, cell width, line height,
columns and lines, in pixels.

| Tool result as | Rows | Of text | Right of 24 |
| --- | ---: | ---: | ---: |
| text | 5,485 | 1.00 | 19 |
| 20 pt, 12 x 24 | 3,795 | 0.69 | 16 |
| 18 pt, 11 x 22 | 3,239 | 0.59 | 13 |
| 16 pt, 10 x 20 (2 cells a patch) | 2,783 | 0.51 | 14 |
| 14 pt, 8 x 17 | 1,792 | 0.33 | 9 |
| 14 pt, 8 x 17, light on dark | 1,804 | 0.33 | 5 |
| 12 pt, 7 x 14 | 1,369 | 0.25 | 3 |
| 10 pt, 6 x 12 | 1,096 | 0.20 | 5 |
| 8 pt, 5 x 10 | 862 | 0.16 | 0 |

The five misses as text are the model's own (it quotes the wrong line of
the Rust file, or adds an `s`). The image misses are reading errors:
transposed digits in 12-digit numbers (763919868597 as 769319868597, and
502362513210 as 502362512310 at 14 and 16 pt), a dropped or added hex
digit, `l` for `1` (`fcf2497cled6025d` at 16 and 18 pt), `svc1` for
`svc2`, `p` for `f`, `slice::u8>` for `slice::<u8>`, a wrong row of the
table, and the line above or below. Below 14 pt the answers are guesses.

Time does not pay for the loss either. An image row costs a prefill row
(7.2-9.2 ms) plus the encoder. `gall vis` on pages, shared GPU, medians
of three: 156 rows 0.66 s (4.2 ms a row), 325 rows 1.07 s (3.3), 520
rows 2.31 s (4.4); the [engine notes](ENGINE.md#vision) give 3.8 at 208
rows and 5.5 at 768, as attention in the encoder grows with
the square of the patches. At 16 pt the four results cost about
2,783 x 11.4 = 32 s against 5,485 x 7.2 = 39 s as text; at 20 pt the
pages are slower than text. The density at which pages are clearly
faster, 14 pt and below, is the density at which recall fails. The
context saving is the row ratio in the table: 0.51 at 16 pt, 0.33 at
14 pt.

A hybrid that keeps the exact parts as text saves little: the words with
a digit, `/` or `_` are 1,177 of the table's 1,716 tokens and 509 of the
log's 830. In a listing (282 of 1,104) and code (134 of 1,561) they are
few, but there the file names and the quoted lines were the misses.

User messages, same material and harness:

- Output pasted in a user message with the question as text: 20 of 24 as
  text (5,358 rows), 14 of 24 as 16-pt pages (2,642 rows), the same
  errors as above.
- A whole short instruction as one page (20 tasks, `whole:` in
  `pages.py`): at 16 pt, 15 right against 13 as text and 14 of 20
  answers the same; the image answers are terser, but 17 + 26 + 8 gives
  53 and `x7Q-k2z_9` is copied as `x70-k2z_9`. At 14 pt, 10 right
  against 13, and 3471 is read as 3417. A short instruction also costs
  more rows as a page than as text: one line is at least 40 pixels high.
- The system prompt and tool definitions: prose is 4 characters a token,
  so `docs/API.md` (2,370 tokens) is 1,334 rows at 14 pt and 1,796 at
  16 pt. With the encoder this is no faster to load, and tool and
  parameter names must be exact. Not tried.

A request field and serve flag that swap tool results of a set length
for pages were written and dropped with these results; the step to
rebuild them is a function on the request before `prompt()` that turns
long tool text into `text:` image parts (page urls are stable, so the
prefix cache and the image cache hold). A larger or better vision model,
or one trained on rendered text, would change the recall column; run
`python3 tools/pages.py target/release/gall "$(gall model)" DIR text
16,10,20,80,60,0` again.

### Skimmed rows

Prefill is bound by expert arithmetic (4.65 ms of 7.2 a row). Give rows
a fidelity by their source. The user's text and the model's own output
get all 48 visits. Tool output gets the prelude and one core pass, or
4 experts a visit. Later tokens then see a skimmed row only in the
layers of the visits it ran. The request for a line range brings a span
back at full fidelity.

Rule out: `gall check` on `ref/2k` with the middle 1,024 rows skimmed.

Measured on 5 December 2026 (4 experts a visit only; fewer visits are
not built). `SKIM=lo,hi,k` gives prefill rows lo to hi-1 the first k of
their 8 experts, with the router weights normalized over those k. It is
off by default. `gall check MODEL ref/2k -ub 512`, rows 512-1535:

| Experts on the skimmed rows | Mismatches in 64 | kl mean | kl max |
| --- | ---: | ---: | ---: |
| 8 (off) | 0 | 1.09e-3 | 2.41e-2 |
| 4 | 3 | 3.89e-3 | 2.87e-2 |
| 2 | 7 | 1.77e-2 | 1.12e-1 |

Prefill of the first 2,048 tokens (`gall pp`, 4 passes of 512, GPU
shared, two runs each): 116.4 and 117.0 tokens/s, against 127.1 and
133.2 with 4 experts on half the rows. That is 9-14% for half the rows
at half the experts, as the expert share of a row (4.65 of 9.25 ms)
predicts. Skimming all tool output at 4 experts would save at most
about 25% of its prefill, and it changes greedy tokens after it.

### Handles in place of copies

On a code edit 82.6% of output tokens copy text in runs of 16+. Drafts
make those copies cheaper; a format can remove them. The runner numbers
each output line with a one-token handle. The model names files and
line ranges by handle, and an edit is a range and its new text. Choose
every keyword from strings that are one token in this vocabulary.

Rule out: tokens out and task success for handle edits against quoted
edits, as for raw commands in the format notes.

### Short prompt tails

Measured on 5 December 2026, GPU shared with four other jobs. `gall
tails MODEL ref/8k.b256/tokens.txt --draft DRAFTER` holds 3,000 tokens,
then feeds n more as the server does with the drafter (`Dr::feed`, then
the last token by `Dr::step`). It gives the median of 3 per n, so this
is the first-token time of a tail of n tokens. Two runs of each build,
interleaved (base, new, base, new), ms:

| n | base | new | base ms a row | new ms a row |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 46.4, 44.4 | 48.0, 50.3 | 45 | 49 |
| 2 | 94.0, 89.7 | 97.4, 103.2 | 46 | 50 |
| 4 | 189.3, 180.4 | 154.2, 167.9 | 46 | 40 |
| 8 | 383.7, 363.8 | 218.3, 248.3 | 47 | 29 |
| 16 | 780.3, 742.6 | 421.1, 486.7 | 48 | 28 |
| 32 | 832.3, 771.7 | 847.8, 967.0 | 25 | 28 |
| 64 | 1,186, 1,089 | 1,176, 1,330 | 18 | 20 |
| 128 | 1,706, 1,544 | 1,813, 1,741 | 13 | 14 |
| 256 | 2,663, 2,427 | 3,537, 2,657 | 10 | 12 |
| 512 | 4,830, 4,477 | 5,288, 4,800 | 9.7 | 9.8 |

The next greedy token is the same in every cell. What changed:

- A tail of 16 tokens or fewer, and the 1-16 rows a batched prefill
  leaves, went through one-row verify passes (about 47 ms a row). They
  now go through verify passes of up to 8 rows (`Dr::feed`): 8 tokens
  374 -> 233 ms, 16 tokens 761 -> 454 ms. The rows of an 8-row pass
  are not bit-identical to one-row passes (slabs of 3+ uses are tiles),
  so a replay of `tools/turns.py` changes the answer in 9 of 21 turns.
  An image row still goes alone.
- The expert sort runs on the GPU (`sort` in `pf.metal`), so a pass is
  one command buffer (four with the drafter's taps) in place of 49
  with a CPU sort between them. The logits are bit-identical (`gall pp
  ref/2k/tokens.txt -n 600 --cmp`: max abs 0.235, kl 1.16e-4 against
  stepping, before and after). It saves nothing measurable: `gall pp
  -n 33` 39.2, 41.6, 42.4 tokens/s before, 42.0, 41.9, 43.0 after;
  `-n 257` 116.1, 114.6, 110.2 before, 114.1, 112.5, 113.4 after. So the 49 round
  trips are not where the 300 ms of a small pass goes.

Where a pass of 20 rows goes (`PROF=1 gall pp ... -n 21`, ms): experts
in 8-column tiles 297 (11% of the tile columns hold a row: 1,451 tile
columns a visit for 160 pairs), Q8_0 attention 43-47, small f16
matrices 40-44 (the router, sink and control matrices: 2-8 threadgroups
each), prep 17, the other small kernels about 50. The tiles are bound
by dequantization, which a tile pays once for 8-32 columns.

Two lossy flags, off by default, cut that:

- `DT=n`: an expert with n rows or fewer goes to float dots (`dt_*` in
  `pfm.metal`, the mat-vec units of `mv.metal`). At 20 rows the experts
  take 199 ms with `DT=2` and 197-203 with `DT=4`, against 297; `DT=8`
  is 231. A variant that decodes a unit once for up to 4 columns was
  slower (register pressure) and was dropped.
- `SD=n`: the small f16 matrices by dots up to n rows: 25.5 against
  42.6 ms at 20 rows.

With `DT=2 SD=32`: tails of 32-256 tokens 706, 1,058, 1,587, 2,635 ms
(one run). But `gall check ... -ub 512`: `ref/short.b256` kl mean 1.36e-3
-> 2.00e-3 (0 mismatches either way); `ref/2k.b256` 0 -> 2 mismatches,
kl 7.20e-4 -> 1.22e-3; `ref/2k` 0 -> 2 mismatches, kl 1.09e-3 -> 1.00e-3.
Float dots move the rows away from the half tiles of the reference,
so these stay off.

Not done: a planner that splits a tail into prefill and verify passes.
At 17-32 rows a prefill pass and verify passes of 8 cost about the same
here (32 tokens: 770-970 ms against 4 passes at about 230 ms), so it
would gain little until the small pass is cheaper.

## Skipped reads, exact

### Block 0 by token id

If nothing mixes positions before the first attention projections, they
depend on the token id only. Compute them once with the same kernel and
keep a table: 2,304 values times q, k and v is 28 KB a token, so 226 MB
for the 8,192 most frequent ids, with a miss computed as now. The bits
are identical. The saving is that block's share of the 12.9 ms of Q8_0.

The causal conv on k and v (`ops.metal`, inputs pos-3 to pos) runs
after the projection, so the table holds the values before the conv.

Rule out: read `model.rs` for a conv over positions before the first
projections of block 0.

Not merged: the gain is not shown in timings and the table is 140 MB.
The code is on branch `block0`.

Built, 4 December 2026 (`T0`, slots of the table, default 4,096; 0
turns it off). Nothing before the projections reads another position:
the embedding row, its norm, and block 0's mix and norm (one block in
the stack, so the softmax weight is exactly 1, and no conv on that
input) depend on the id only. The conv on k and v is in `post`, after
the table. So q, gate, k, v and rel (8,576 floats, 34 KB) are a
function of the id.

In `step()` the token is the GPU's own greedy id (`Model.greedy`), so
the lookup is on the GPU: `look` (ops.metal) finds id mod 4,096 in a
direct-mapped table, copies the row in on a hit, and writes the grids
of the five mat-vecs, which run as indirect dispatches with no groups
on a hit. `fill` stores the row on a miss. The table is 140 MB.

- bits: `gall run` of 128 tokens on `tests/short`, `--vt 0.01,0.01`
  (the second decode of the same tokens hits the table on every
  step): the hash of every step's logits is the same with `T0=0` and
  with the table, in both decodes, in all runs; the tokens are those of
  the build before. `gall check` on `ref/short -n 64` and `ref/2k`
  prints the same figures with `T0=0` and with the table (0
  mismatches, kl mean 1.05e-4 and 9.90e-4).
- bytes: block 0's projections are 19.3 MB (q is Q6_K, the rest Q8_0),
  0.22 ms at 87 GB/s. A direct-mapped table of 4,096 hits 72% of the
  tokens of `ref/2k` and 84% of `ref/8k` (simulated over the token
  files), so the estimate is 0.16-0.19 ms a token, 0.4-0.5%.
- time: under the 3% that shows on this machine today, with four
  other agents on the GPU. Three interleaved pairs, GPU ms a token,
  first decode and second: `T0=0` 45.6/47.7, 44.4/45.6, 45.2/47.4;
  table 40.0/40.1, 43.7/45.7, 45.6/46.8. Medians 45.2/47.4 against
  43.7/45.7; the pairs spread more than the estimate, so the gain is
  not shown.

Prefill and passes do not use the table. Prefill (`pf.rs`) runs block
0 as a mat-mat over the batch, where the weight read is shared by all
rows; a hook there would gather the hit rows from the table and run
the tile on the misses only, which saves arithmetic, not bytes. A pass
(`dr.rs`) reads the weights once for its 1-8 rows, so it skips the
read only when every row hits: a per-row `look` and one indirect grid
for the tile, for at most 0.22 ms of a pass of 40-140 ms. Neither is
worth its code.

### Columns the activation zeroed

If the expert activation gives exact zeros, the matrix after it needs
only the columns of nonzero inputs. Those tensors would be stored by
column, and the kernel would skip the blocks of zero columns. The same
applies to an attention gate that closes exactly.

Rule out: a histogram of exact zeros after `act` and at the gate over
96 tokens.

Ruled out, 4 December 2026. Over 96 greedy tokens (all 48 visits, the
8 x 1,152 outputs of `act` and the 3,072 gated outputs of `merge`):

| prompt | `act` exact zeros | under 1e-3 of max | gate exact zeros |
| --- | ---: | ---: | ---: |
| `tests/short` | 63 of 42.5 M | 14.4% | 0 of 14.2 M |
| `ref/2k` | 80 of 42.5 M | 13.2% | 0 of 14.2 M |

The activation is smooth (tanh times sigmoid), so an exact zero needs
a zero input, and the gate is a sigmoid that underflows only below
-88. A kernel that skips exact zeros skips nothing. Skipping the small
values is lossy and was not built.

### One dispatch a token

The small-kernel chain runs 3 ms over its floor, and the cost is each
kernel's own latency. One persistent kernel could run the whole token:
its threadgroups read a program of phases and wait on an atomic counter
in a shared buffer. Metal does not promise that all threadgroups run at
once, so a phase could stall; the test is whether it does on this GPU.

Ruled out, 4 December 2026, by a small experiment (a Swift program, not
kept): 200 phases, in each a group reads what another group wrote in
the phase before, against 200 dispatches of the same work with a
barrier between them in one concurrent encoder. µs a phase, best of
two:

| groups x threads | dispatches | one kernel, counter |
| --- | ---: | ---: |
| 8-64 x 32 | 1.17-1.21 | 0.97-1.03 |
| 128 x 32 | 1.28 | 1.24 |
| 256 x 32 | 1.41 | 1.98 |
| 512 x 32 | 1.72 | 3.74 |
| 1,024 x 32 | 2.55 | stalls |

- All groups run at once up to 512 x 32 (and 64 x 256); at 1,024 x 32
  the waiting groups hold the GPU and the rest never start. A mat-vec
  of the chain has up to 1,563 groups, so a persistent kernel would
  have to loop over its tiles.
- The counter must be read with an atomic add of 0. A relaxed atomic
  load in the wait loop never saw the other groups' adds: every phase
  ran to the spin limit (time grew 10 times with the limit).
- A phase boundary costs about 1 µs either way. Over the about 1,000
  dispatches of a token the counter saves at most 0.2 ms, and it is
  slower at 256 groups or more. The chain's 3 ms over its floor is the
  latency inside each small kernel (dependent loads, one threadgroup
  sums), which one kernel does not remove. The bar to build it was 1.5 ms a
  token, so it was not built.

### Head beside the next token

The head is 3.6 ms and comes last. Start block 0 of the next token on
dspark's first guess while the CPU computes the head, and roll back on
a miss. This gains only if the bus has room above 87 GB/s with both
readers.

Rule out: a CPU read loop over 1 GB beside `gall run`; if decode slows
by the CPU's share, the bus is full and the idea is dead.

Ruled out, 4 December 2026. `gall run` of 192 tokens on `tests/short`,
alone and with 4 CPU threads that read 1 GB in a loop (NEON adds),
started when decode starts, three interleaved pairs on a shared
machine. A token reads 2.9 GB.

| run | alone, GPU ms | beside the reader | reader GB/s |
| --- | ---: | ---: | ---: |
| 1 | 64.8 | 73.8 | 38.5 |
| 2 | 52.3 | 70.6 | 40.4 |
| 3 | 44.5 | 69.9 | 41.1 |

The reader alone ran at 53.3 GB/s. Beside it decode fell from 45-65
GB/s to 39-42 GB/s, and the two together came to 78-83 GB/s, under
the 87 GB/s that the GPU reaches alone. The bus has no room for a
second reader, so the head and the next token's block 0 cannot overlap
for a gain.

The variant with no CPU is done in part: with `Model.greedy`, `step()`
commits the next token before the wait, on the GPU's own greedy id, so
its whole body runs straight after the head and only its head waits
for the CPU (the event). What is left is to start block 0 before the
head ends, which needs a guess (the drafter) and a second reader of the
bus at the same time, and the test above says the reads only share
87 GB/s.

### A head over allowed tokens

Built, off by default: `gall serve --ascii`, or `"ascii": true` in a
request ([API](API.md)). The answer is the one the model gives when
every token outside the set has a logit of minus infinity. The set
(`Tok::ascii`) is 103,343 of the 200,058 tokens: the 103,283 whose bytes
are all printable ASCII, newline or tab, and the 60 control tokens.

Layout. The allowed ids lie in 24,119 runs, so a list of row ranges is
no help, and pairs of rows would cover 127,456 rows. A kernel over a
list of rows would need new mat-vec and slab kernels. Instead the
allowed rows are copied once into one Metal buffer. `Gpu::put` places
that buffer at a file offset past the end of the file, so the existing
mat-vec and the slab kernels of `dr.rs` read it as a tensor. The copy is
allocated, not mapped: 104,064 rows of 1,584 bytes, 164.8 MB, filled
from the mapped file on the first request with the flag (28 ms) and kept
until the model unloads. The `best` kernel maps the row of the greedy
maximum to its token id (one line in `ops.metal`), and
`Model::logits_row` puts the rows back at their ids with minus infinity
between them.

Placement. The serial mat-vec gives a row the same bits wherever it
lies. The slab kernel of a pass of 3 or more rows (`drm.metal` XT, 16
rows a threadgroup on 8 x 8 simdgroup matrices) does not: with the rows
in id order, 9,362 of the 103,343 logits of an 8-row pass differed from
the full head, by up to 5.7e-6, and rows placed by id mod 8 still
differed. So token t goes to a row 16q + t mod 16. A class with fewer
tokens repeats its last one, which gives 721 repeated rows. A repeat has
the bits of its original and maps to the same id. With this placement,
a step and passes of 2, 3 and 8 rows on `ref/short` gave every allowed
logit the bits of the full head, and the greedy id of the gpu was the
argmax of the masked full logits.

Time of the head, `PROF` (each dispatch in its own command buffer),
medians of 3, full and allowed rows interleaved, gpu shared with other
agents. For passes the figure is all the Q5_K slab dispatches; of these
only the head changes.

| Rows | Full head, ms | Allowed rows, ms | Saved, ms |
| ---: | ---: | ---: | ---: |
| 1 (step) | 3.87 | 2.04 | 1.83 |
| 2 | 6.29 | 3.78 | 2.51 |
| 4 | 8.24 | 4.94 | 3.30 |
| 8 | 9.37 | 5.55 | 3.82 |

That is about 4% of a 42 ms step and 3% of an 8-row pass. In
`tools/calls.py`, three runs off and on interleaved, with the same
output each time, the medians were 32.7 and 33.4 tokens/s for the write,
33.7 and 34.4 for the edit, and 28.9 and 28.9 for the shell command.
Without drafts, the `b1.json` replay took 7.31 s a turn with the
reference and 7.05 s with the flag (one run each, not interleaved).

Exactness. The reference is this build with the full head and every
other logit set to minus infinity before sampling, with the drafter's
shortlist masked the same way (a temporary patch). Over
`tools/turns.py --replay` of the `b1.json` transcripts, 21 of 21
answers (2,167 tokens) were equal; with `--no-draft`, 21 of 21 (2,180
tokens), which covers the greedy id that runs ahead; over
`tools/calls.py`, 3 of 3. The drafter's mask (`Dr::mask`) sets the bias
of each shortlist slot outside the set to minus infinity, so drafts hold
only tokens that the target can take; its head still scores all 32,768
slots. With the drafter unmasked, the reference and the flag differed
in 6 of 21 answers, because drafted output depends on which rows a pass
verifies ([drafter notes](DRAFT.md#exactness)). The share of draft rows
kept hardly moved (82.8% unmasked, 82.7% masked). With the flag off,
`gall check ref/short -n 64` gives the figures of main (0 greedy
mismatches, KL mean 1.05e-4, max 1.92e-3), `gall dr --drift 1,2,8 -o
400` on `ref/short.400` gives the hashes of main (ff13d73dfa921dd5,
b8bcd493f6943ecd, 0f1092e8849fdb57), and the replay gives 21 of 21
answers equal to main.

Cost to the output. In the recorded `b1.json` answers, 10 of 1,757
text tokens are outside the set, in 4 of 21 answers: six " —" in one list,
" ≤", two " —" and " →". With the flag, the list used "(cold):", the
others "<=" and "to", and one answer changed its wording. A file with
other characters cannot be written or edited exactly, so for hax the
flag is lossy, as the [format notes](FORMAT.md) say.

Ruled out: tighter sets. In a tool call's JSON the grammar allows few
tokens only at the wrapper and the keys, about 10 tokens a call, and
`ahead()` already drafts those for a pass. A pass has one head for all
its rows, and a set for each step needs the grammar run over all
200,058 tokens on the CPU and a new copy of rows. A `response_format`
string allows every token; only a schema of `enum` or `const` values
would give a small set. In the format notes, none of 201 constrained
JSON positions allowed only one token.

## Weighed and dropped

- The model as its own drafter, by halting after one core pass: a
  draft token costs over 10 ms against about 1 ms for dspark.
- Q8_0 as two 4-bit planes with a bound that says when to read the low
  plane: the bound grows through 48 visits and excludes nothing, as
  the head bound did.
- Lossy decode now and exact rows later in a batch: about 30 ms and 9
  ms a token, against 40.
