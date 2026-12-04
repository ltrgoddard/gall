# Untried ideas

A brainstorm of 4 December 2026 for more speed on the 24 GB M2 Air.
Nothing here is built or measured. Each estimate is derived from the
figures in [limits](LIMITS.md), [speculative decoding](DRAFT.md) and
[a fixed output format](FORMAT.md), and each idea names the measurement
that would rule it out.

The floor in limits is 33 ms for one token that reads 2.9 GB once. The
ideas below do not lower that read. They get more tokens from one read,
need fewer tokens for the same work, or skip the read.

| Idea | Exact | Estimate |
| --- | --- | --- |
| Eight streams on one read | yes, per stream | 59 tokens/s summed, against 25 |
| Stored rows for files | no | 65 MB read against 14 s of prefill |
| Tool output as an image | no | prefill, by tokens per image |
| Skimmed rows | no | prefill 2-3 times faster for tool output |
| Handles in place of copies | changes output | 82.6% fewer tokens on a code edit |
| Answers from past turns | yes | a hit costs prefill, not decode |
| Drafts from hidden-state lookup | yes | more rows kept a pass |
| The agent runs ahead of the shell | yes, after rollback | the wait for each tool |
| Block 0 by token id | yes | one block's projections |
| Columns the activation zeroed | yes, if zeros are exact | part of 16.1 ms |
| One dispatch a token | yes | up to 3 ms of 40 |
| Head beside the next token | yes | up to 3.6 ms, if the bus has room |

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

### Handles in place of copies

On a code edit 82.6% of output tokens copy text in runs of 16+. Drafts
make those copies cheaper; a format can remove them. The runner numbers
each output line with a one-token handle. The model names files and
line ranges by handle, and an edit is a range and its new text. Choose
every keyword from strings that are one token in this vocabulary.

Rule out: tokens out and task success for handle edits against quoted
edits, as for raw commands in the format notes.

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

## Weighed and dropped

- The model as its own drafter, by halting after one core pass: a
  draft token costs over 10 ms against about 1 ms for dspark.
- Q8_0 as two 4-bit planes with a bound that says when to read the low
  plane: the bound grows through 48 visits and excludes nothing, as
  the head bound did.
- Lossy decode now and exact rows later in a batch: about 30 ms and 9
  ms a token, against 40.
