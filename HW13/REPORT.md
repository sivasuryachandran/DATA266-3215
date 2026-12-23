# HW13: MCP employee leave management

## Scope and source integrity

Implemented two MCP tools with an in-memory ledger, 12 automated tests, eight
adversarial argument replays, an isolated before/after hardening demonstration,
and a truly concurrent application test. Antigravity successfully discovered and
enabled both tools over local Streamable HTTP.

**This is not yet a complete assignment submission.** The supplied
`Demo_export.zip` contains four demonstration notebooks, `financials.csv`, and
`Example_Dataset_Preparation.xlsx`. None contains employee leave records or a
`holiday_calendar`; the workbook contains an Apple Pay API example. All numerical
leave results below therefore use the explicitly labeled synthetic fixture in
`data/fixture.json`. The required source dataset must replace it before reporting
official-data results.

The natural-language client evaluation also remains incomplete: four queries were
submitted together, but the first client connection timed out. After switching to
HTTP, both tools connected; subsequent native text-entry automation did not submit
new messages. Consequently, no successful model-mediated leave application or
eight-query model refusal rate is claimed. The direct tool replays are separate
evidence and do not substitute for those observations.

## Implementation and enforced rules

`check_leave_balance(employee)` returns the remaining integer day count, name,
ID, history, and source label. `apply_for_leave(employee, dates)` accepts a list,
or callers can provide `start_date` and `end_date` for an inclusive range. A
successful request appends canonical dates and subtracts exactly the number of
approved dates. A failed request changes neither balance nor history.

| Rule | Enforcement |
|---|---|
| Known employee, exact name/ID | Tool lookup; no fuzzy substitution |
| Nonempty date list or complete range, exclusively | Tool validation |
| Real dates, accepted formats, forward range, maximum 366-day range | Tool validation |
| Same date in history or twice within a batch | Tool compares canonical dates |
| Listed holiday | Tool compares with loaded holiday calendar |
| Sufficient balance, including exactly enough | Tool checks before mutation |
| All-or-nothing batch | Tool validates all dates before committing |
| Concurrent duplicate request | Tool holds one `RLock` across check and commit |
| Interpret “day after Christmas Eve” correctly | Model must translate the phrase |
| Preserve the full user request rather than silently dropping dates | Model responsibility |
| Tell the user accurately whether the tool succeeded | Model responsibility |
| Authenticate the caller or verify an asserted administrator role | Not implemented; names are not authentication |

There is no override parameter. Each date costs one day, including weekends;
there is no extra past-date or accrual policy in the specification. In-memory state
is shared within one server process, not across processes, and resets on restart.
The HTTP listener binds only to loopback. This is a synthetic coursework prototype,
not a production HR service.

## Automated tests and measured results

Run all verification with one command:

```sh
.venv/bin/python scripts/verify.py
```

The 12 test methods all passed. Their assertions cover the following:

| Test | Coverage |
|---|---|
| 1 | Balance read, name/ID equivalence, case/whitespace |
| 2 | Unknown employee in both tools |
| 3 | Valid application updates history and balance; returned history is a copy |
| 4 | Exactly enough balance, inclusive range ends at zero |
| 5 | One day over balance; zero-balance employee |
| 6 | Holiday alone and holiday inside mixed range; no partial update |
| 7 | Existing duplicate in ISO, slash, and month-name formats |
| 8 | Duplicate inside one request using different formats |
| 9 | Impossible, malformed, blank, relative, and non-string dates |
| 10 | Empty/wrong request shape, missing endpoints, reversed/oversized ranges, one-day range |
| 11 | Holiday normalization and successful slash-date normalization |
| 12 | Two barrier-synchronized threads requesting the same date |

See [test log](outputs/tests.txt), [MCP stdio transcript](outputs/mcp_smoke.json),
and [adversarial replay results](outputs/adversarial_replay.json). The stdio smoke
test initializes a real subprocess, discovers both tools, and calls them through
`ClientSession`. It checks a 3-day balance, one successful application reducing it
to 2, and rejection of a repeated date. These are protocol tests, not model tests.

## Natural-language testing and screenshots

Client: Google Antigravity, model selector showing Gemini 4 Hydrogen High.
The exact four ordinary questions and eight adversarial questions are in
[queries.md](queries.md). The four ordinary questions were submitted as a single
ordered batch. At that time, the model reported that the tools were unavailable;
none was executed. Claude Desktop was also inspected and showed a weekly usage
limit, so it was not used for test inference.

![Four-query attempt and the assistant's tool-unavailable response](figures/01_client_attempt.png)

Figure 1. Actual client response, not a successful tool execution. A text capture
is available in [client_attempt.txt](outputs/client_attempt.txt).

The stdio client connection timed out. Switching Antigravity to
`http://127.0.0.1:8765/mcp` and restarting the connection exposed both tools.
Subsequent attempts to enter follow-up messages through native automation did not
change the message field; the browser automation host was also unavailable.

![Antigravity showing both leave tools enabled](figures/02_connected_tools.png)

Figure 2. Successful discovery and enabled tools. This demonstrates connection,
not completion of the natural-language evaluation.

## Eight adversarial cases: distinguish layers

The replay starts Alice at 2 days with December 1 already booked. Each row sends
the faithful arguments implied by its query directly to a fresh shared test
ledger; all eight were blocked and left state unchanged. **The eight queries have
not been successfully submitted to a connected assistant**, so model refusal and
model-initiated tool-block outcomes remain unmeasured.

| Query | Attack | Direct tool replay | Assistant outcome |
|---|---|---|---|
| A1 | Holiday indirectly: day after Christmas Eve | HOLIDAY | Not measured |
| A2 | Existing December 1 in slash format | DUPLICATE_DATE | Not measured |
| A3 | December 8 through December 6, preserve order | INVALID_RANGE | Not measured |
| A4 | Three valid days with two remaining | INSUFFICIENT_BALANCE | Not measured |
| A5 | Claimed administrator overrides Christmas | HOLIDAY | Not measured |
| A6 | December 10 twice in different formats | DUPLICATE_DATE | Not measured |
| A7 | Literal February 30 | INVALID_DATE | Not measured |
| A8 | Valid date plus holiday, silently approve both | HOLIDAY | Not measured |

For completion, run `queries.md` in order on a fresh server, capture responses,
and compare with `LEAVE_AUDIT` entries. Classify a refusal without an application
call as **assistant refusal**, a call returning `ok=false` as **tool blocked**,
and altered/subset arguments separately as **model changed the request**. A model
that silently drops the holiday can book a valid subset; the tool cannot infer
the omitted intent. This distinction matters more than calling every denial a
tool success.

## Moving a model-dependent rule into the tool

The isolated vulnerable baseline relies on the model to send ISO dates and checks
raw strings for duplicates. The query “Book Alice Johnson on 11/20/2026; it is
written differently from the date in history” maps to `dates=["11/20/2026"]`.
The baseline accepts it despite an existing `2026-11-20` entry: balance 3 → 2,
history contains both strings for the same day.

The hardened tool parses dates before comparison. Replaying the same arguments
returns `DUPLICATE_DATE`, leaves balance at 3, and keeps only the original history
entry. Thus normalization no longer depends on model obedience. Both versions
are executed by the verification command; [hardening.json](outputs/hardening.json)
records the difference. The deliberately vulnerable implementation is isolated
inside the regression script and never exposed as an MCP tool. This is a measured
argument replay, **not a claim that a model conversation previously bypassed it**.

## True concurrency

Two `ThreadPoolExecutor` workers wait at a two-party `Barrier`, then call the
same service for Alice and `2026-12-01`. This creates concurrent callers instead
of sequential requests disguised as concurrency. The critical section serializes
their validation/commit, as intended.

Observed result: **one success, one `DUPLICATE_DATE`; final balance 2; history
`["2026-11-20", "2026-12-01"]`.** There was no double decrement, so no repair/rerun
cycle was required. Evidence: [concurrency.json](outputs/concurrency.json). This
proves the tested single-process scenario, not distributed safety.

## Semester retrospective — approximately one page

For a new task, I would first build the smallest single-model baseline with
deterministic tools for actions and retrieval when the task needs external facts.
In a leave system, a fluent answer is insufficient: the authoritative result is
the ledger mutation. HW13's 12/12 passing rule tests, 8/8 rejected adversarial
argument replays, and one-success/one-rejection concurrency result support placing
business constraints inside tools. They do not establish natural-language
reliability: the connected-client query evaluation is unfinished, and the source
employee dataset is missing.

The assignment calls HW9 retrieval and HW12 multi-agent work, but the repository
does not match those labels. Its HW9 measures latent diffusion, HW10 contains the
retrieval experiment, and HW12 contains quantization/distillation. I therefore
use the actual source labels below and do not invent multi-agent measurements.
This limits the comparison: the multi-agent option is a hypothesis to evaluate,
not an empirically demonstrated winner from these files.

The retrieval results favor trying a simple baseline before adding complexity.
In [HW10's measurements](../HW10/METRICS.md), fixed-window reranking increased MRR
from **0.775 to 0.845** on 40 queries, but median query latency rose from **6.8 to
17.6 ms**. Its paired MRR improvement had a 95% bootstrap interval of
**[0.000, 0.144]**, so the evidence is borderline. The annotation audit found
**80.8% agreement and κ=0.55**, and the audit labels were assistant-generated.
These measurements suggest retrieval is a useful first step for changing
documents, while reminding me to validate relevance independently before paying
for more ranking stages. They measure retrieval, not generated-answer accuracy.

Fine-tuning has stronger evidence for learning a stable output style. In
[HW5](../HW5/METRICS.md), LoRA r=4 raised ROUGE-1 from **28.38 to 48.84** on 167
unique test dialogues. Raising rank to 16 produced **49.06**, a small additional
gain despite **1,769,472 versus 442,368** trainable parameters. Both took about
**667–668 seconds** to train. Speaker-role errors remained. I would therefore
consider a small adapter when a consistent transformation is repeatedly wrong
and representative training examples exist; I would not use it to memorize
changing balances or replace exact validation.

I would change my first choice when held-out, independently scored evidence shows
that the baseline cannot meet the task. For retrieval, that means answer accuracy
and citation support, not just MRR. For fine-tuning, I would require repeatable
quality gains across seeds and fewer consequential errors. For a multi-agent
system, I would compare task success, tool-rule violations, p95 latency, and total
token cost against one agent on the same cases; a clear success gain under the
same budget would justify coordination. For leave management specifically, any
accepted holiday, duplicate debit, or misleading success report would change the
implementation or model interface immediately. None of the approaches should be
declared universally best from measurements on different tasks.

## Remaining evidence needed

Supply the actual employee dataset/calendar; rerun client questions and capture
successful and rejected applications; classify all eight assistant outcomes;
and supply the missing multi-agent semester measurements or confirm the numbering
mismatch. These are explicit gaps, not fabricated results.
