# A fixed output format

Options for an agent that only emits shell commands (or another fixed
language), and what each could gain. Estimates use the figures in
[limits](LIMITS.md) and [speculative decoding](DRAFT.md). Nothing here
is built.

## Where the time goes in an agent turn

A turn is a short command out and a long command output in. Decode costs
about 40 ms a token; prefill costs 7-26 ms a row by batch size. Output
of 2,000 tokens from `ls -R` or a build log costs more to read than the
command costs to write. The format must therefore control both sides.

## Options

| Option | Exact | Estimated gain |
| --- | --- | --- |
| Raw commands, no JSON wrapper | yes | 12% fewer tokens out |
| No prose, no reasoning | changes output | the largest, by task |
| Bounded command output | changes input | prefill, by task |
| Head over the format's tokens | yes, under the grammar | about 1.8 ms of 40 a token |
| Copy and shell drafts | yes | more rows kept a pass |
| Drafter trained on the format | yes | more rows kept a pass |
| Fine-tune of the main model | no | fewer tokens, better choices |
| Experts dropped for the domain | no | memory, not time |

### Raw commands

A JSON tool call escapes quotes, backslashes and newlines. `mac/build`,
`mac/test` and `mac/send` (5,350 bytes) are 2,174 tokens as raw text and
2,459 as a JSON string, 13% more. A format that puts the command after
a fixed marker and ends it with one stop token needs no escapes and no
tool-call parser. The model is trained on JSON tool calls, so a few-shot
prompt or a fine-tune must teach the new form.

For short commands the fixed part dominates: `{"command": ...}` adds 8
tokens to commands of 4-14 tokens, before the template's own tool-call
markers. The wrapper is predictable, so drafts keep most of it at a
fraction of a step a token. A few-shot prompt is prefilled once into a
saved prefix. The open cost is quality: one extra step from a malformed
or worse command costs more than the wrapper saves in many steps.
Compare both forms on one task set, with drafts on, by time and
success.

### No prose

With reasoning off and no text between commands, each step is the
command only. This removes more tokens than any engine change saves in
time. A one-line comment before each command gives some of the quality
of reasoning at a small cost.

### Bounded command output

The agent's runner can cut each output to its first and last lines, with
a count of the lines left out, before prefill. The system prompt stays
fixed so that a saved prefix covers it.

### A head over the format's tokens

The head multiplies 0.46 G weights, about 3.6 ms of the 33 ms floor.
Under a grammar that allows only a set of tokens, the logits of the
other tokens are never used, so a head over the allowed rows gives the
same tokens. The three files above use 502 distinct tokens of the
vocabulary. About 103,000 of the 200,058 tokens are printable ASCII,
so an ASCII grammar halves the head and saves about 1.8 ms a token
(4-5%). Edits and writes need non-ASCII text, so for hax this is lossy.
The unconstrained case is ruled out in [limits](LIMITS.md): no bound excludes a row.

Forced tokens were ruled out for JSON (0 of 201 constrained positions
allow one token). A custom format can have fixed keywords, but each
still needs a decode step, so the gain is the same as a kept draft.

### Drafts from the format and the shell

Code drafts at 1.46 times the serial rate and prose at 0.97. Commands
repeat paths and names from earlier output, which copy drafts already
propose. The runner can also propose drafts from the shell itself:
paths that exist, command names on `PATH`, and flags from completion
scripts. The main model verifies each draft, so output does not change.

The dspark drafter can be trained again on command transcripts. It is
small, and its acceptance sets how many rows a pass keeps. At 7 rows
proposed, each extra row kept is worth about 40 ms.

### Fine-tune of the main model

A LoRA fine-tune on transcripts in the format teaches the format, makes
commands shorter, and needs fewer steps for a task. It changes the
model, so `gall check` against llama.cpp no longer applies; the
reference must be the tuned model.

### Experts dropped for the domain

A token reads 8 experts a visit, whatever the domain, so dropping the
experts that commands never use saves memory, not time. The saved
memory can hold a longer context. Dropping experts from the 8 changed
greedy tokens in every test (limits, review of inkling-rs).

## Order of work

1. Raw commands, no prose, bounded output: no engine change.
2. Shell drafts in the runner, then a drafter trained on transcripts.
3. A grammar for the format, then the head over its tokens.
4. A fine-tune, if the base model does not hold the format.
