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
(median 0.04-0.06 s a session), so the wait to hide is small. Ruled out for this agent
style.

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

Rule out: image rows for an 80 by 100 character page, and recall of
one line from it.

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

### Columns the activation zeroed

If the expert activation gives exact zeros, the matrix after it needs
only the columns of nonzero inputs. Those tensors would be stored by
column, and the kernel would skip the blocks of zero columns. The same
applies to an attention gate that closes exactly.

Rule out: a histogram of exact zeros after `act` and at the gate over
96 tokens.

### One dispatch a token

The small-kernel chain runs 3 ms over its floor, and the cost is each
kernel's own latency. One persistent kernel could run the whole token:
its threadgroups read a program of phases and wait on an atomic counter
in a shared buffer. Metal does not promise that all threadgroups run at
once, so a phase could stall; the test is whether it does on this GPU.

### Head beside the next token

The head is 3.6 ms and comes last. Start block 0 of the next token on
dspark's first guess while the CPU computes the head, and roll back on
a miss. This gains only if the bus has room above 87 GB/s with both
readers.

Rule out: a CPU read loop over 1 GB beside `gall run`; if decode slows
by the CPU's share, the bus is full and the idea is dead.

## Weighed and dropped

- The model as its own drafter, by halting after one core pass: a
  draft token costs over 10 ms against about 1 ms for dspark.
- Q8_0 as two 4-bit planes with a bound that says when to read the low
  plane: the bound grows through 48 visits and excludes nothing, as
  the head bound did.
- Lossy decode now and exact rows later in a batch: about 30 ms and 9
  ms a token, against 40.
