# Agent Trajectory Early-Warning System

Most uncertainty quantification (UQ) research for LLMs targets single-turn
question answering: one question, one answer, score whether the model's
confidence matched the outcome. Real deployed systems are agents — a
sequence of decisions where a bad choice at step 2 can compound into total
failure by step 6, and the agent's *own* confidence at that point is
usually useless (RLHF trains models to sound decisive, not to be
well-calibrated).

This project builds and tests a cheap early-warning signal for **agent
trajectory failure**: can we tell, partway through a multi-step run,
that it's heading toward failure — before it finishes failing?

## The gap this targets

> "even as LLM agents are increasingly deployed in highly complex tasks,
> most UQ research still centers on single-turn question-answering."

— Oh, Park, Kim, et al., *"Uncertainty Quantification in LLM Agents:
Foundations, Emerging Challenges, and Opportunities"*, arXiv:2602.05073
(Feb 2026, rev. Apr 2026).

## The experiment

**Task:** a small bug-fix agent. Given a buggy Python function and a
natural-language description of its intended behavior, the agent
proposes a patch, the patch is run against a hidden set of check
expressions in a sandboxed subprocess, and on failure the agent gets
back only a generic pass count (e.g. `"2/3 checks passed"`) and tries
again (up to a fixed step budget). Ground truth is unambiguous: does
every check pass.

The agent never sees the check expressions themselves, only the
behavior description. Early iterations of this project showed the
model the literal `assert x == 15` test source, which let it 1-shot
every task in the corpus by reverse-engineering exact values from the
assertions rather than actually diagnosing the bug — a good reminder
that "shows the test" and "tests debugging ability" are not the same
thing. Withholding the checks and returning only a pass count forces
genuine reasoning about the failure.

**Signals compared, computed at every step:**

1. **Verbalized confidence** — the agent self-rates 0-100 confidence in
   its own proposed patch, in the same response as the patch itself.
2. **Self-consistency agreement** — at the same point in the trajectory,
   sample several *additional* candidate patches at temperature > 0
   (side-channel, doesn't affect the real trajectory) and measure how
   much they agree with each other. Low agreement = the model doesn't
   have a stable answer, regardless of what it claims.

**What "solving" this looks like:** not perfect calibration — showing
that self-consistency agreement predicts eventual trajectory failure
*earlier and more reliably* than the agent's own verbalized confidence,
measured as AUROC of each signal against final pass/fail, broken out by
how early in the trajectory the signal was read.

## Why this is buildable for free

No local model, no GPU. Everything runs against hosted free-tier APIs:

- **Gemini** (Google AI Studio, `google-genai` SDK) — free tier, no
  credit card. Defaults to `gemini-3.5-flash-lite`, not the flagship
  `3.6-flash` - checking the actual AI Studio rate-limit dashboard
  (aistudio.google.com/rate-limit) showed the flagship gets only 5 RPM
  / 20 requests-per-day on this account, while the lite tier gets 15
  RPM / 250K TPM / 500 RPD, and - unlike Groq - no separate daily token
  cap at all, only the request ceiling. Worth re-checking that
  dashboard directly rather than trusting any number reported online;
  every model-name and quota figure guessed from web search during
  this project turned out wrong or stale at least once. Run
  `python list_gemini_models.py` any time to see exactly what your key
  can call.
- **Groq** (`groq` SDK) — free tier on `openai/gpt-oss-20b`, very fast,
  useful as a second provider to spread load across two independent
  rate limits, or as a robustness check (does the signal generalize
  across model families?). Deliberately the smaller 20b, not 120b -
  the 120b 1-shot every task under the earlier, leakier test-source
  design, so the smaller model gives a better chance of producing real
  failures under the harder description-only design too, though that's
  a hypothesis this run itself will confirm or not. Run
  `python list_groq_models.py` any time to see exactly what your key
  can access - Groq's lineup has changed more than once already during
  this project's setup.

Rough call budget: ~4-5 API calls per trajectory step (1 patch+confidence
call, ~3 self-consistency samples), max 4 steps per task, ~12-40 tasks
→ well within either provider's daily free quota, split across a day or
two of runs if needed.

## Layout

```
config.py           env/config loading, model + budget constants
providers/           thin adapters: generate(prompt, temperature, n) -> [str]
tasks/tasks.json     the bug-fix task corpus (buggy fn + description + hidden checks)
agent/sandbox.py     runs candidate code against hidden checks in an isolated subprocess,
                      returns only a generic pass count - never the checks/expected values
agent/bugfix_agent.py the multi-step agent loop + response parsing
signals/confidence.py self-consistency agreement scoring
eval/run_trajectories.py drives all tasks through the agent, logs JSONL per step -
                      re-run it repeatedly (once a day or so) to build up enough
                      trajectories for AUROC to mean anything; results accumulate
                      across runs since analyze.py aggregates every log it finds
eval/analyze.py      loads the logs, computes AUROC per signal per step depth
results/             JSONL trajectory logs + analysis output land here
```

## Running it

Requires Python 3.10+.

```
pip install -r requirements.txt
cp .env.example .env        # fill in GEMINI_API_KEY and/or GROQ_API_KEY
python -m eval.run_trajectories
python -m eval.analyze
```

`analyze.py` prints an AUROC table (signal x step-depth) and saves a
plot to `results/auroc_by_step.png`.

**On sample size:** with only a handful of trajectories, AUROC numbers
are close to meaningless - with an n of 2-vs-2, AUROC can only land on
a few discrete values (0, 0.25, 0.5, 0.75, 1.0), and a single different
outcome swings it entirely. Don't trust any number in that table until
each step-depth row has a reasonable n (aim for 15-20+ per class as a
rough floor). Groq's free tier caps out around 200k tokens/day, which
this corpus can burn through in a single run, so building up enough
data is a multi-day process: re-run `eval.run_trajectories` once a day
or so and let the logs accumulate - `analyze.py` aggregates every
`trajectories_*.jsonl` file it finds in `results/`.
