# Automated experiment – modified Caesar cipher

The `experiment.py` script repeats the experiment from the paper on a larger set of inputs,
with more repetitions and several prompt variants. It stores the model's raw response for
every attempt, producing an auditable trail.

## Installation

```powershell
python -m pip install -r requirements.txt
```

Set the API keys in environment variables: `ANTHROPIC_API_KEY`, `OPENAI_API_KEY`
and `GEMINI_API_KEY` (or `GOOGLE_API_KEY`).

## Procedure

```powershell
python experiment.py selftest
python experiment.py inputs --n-per-category 10
python experiment.py run --models anthropic:claude-opus-5-5 openai:<model> google:<model> --reps 5 --tools off --dry-run
python experiment.py run --models anthropic:claude-opus-5-5 openai:<model> google:<model> --reps 5 --tools off
python experiment.py analyze
```

- The first command verifies that the reference cipher and the metrics give the same numbers as the paper.
- `--dry-run` prints the number of calls and the prompt texts, but sends nothing. With 41 inputs,
  4 prompts, 5 repetitions and 3 models that is 2,460 calls. With `--tools both` it is twice as many.
- You can interrupt the run at any time. The next run continues where it left off (`results.jsonl`).
- `analyze` creates these files:
  - `scored.csv`: one row per attempt,
  - `summary.csv`: model × prompt × tools, with exact match and 95 % Wilson interval,
  - `summary_by_category.csv`: breakdown by input type.

## Before running

1. Put the **verbatim** wording of the original prompt into `PROMPT_ORIGINAL` in `experiment.py`.
2. Fill in the exact OpenAI and Google model IDs you want to test.
3. Temperature is not sent. Newer Claude models reject it, so all models run
   with the provider's default setting. State this setting in the paper.
4. Server-side "fallbacks" are intentionally not used with Claude. Otherwise a different
   model would answer on a refusal.

## Prompt variants

The prompts themselves (and the input words) are intentionally in Slovak, as in the original
experiment; English translations are given as comments in `experiment.py`. The parser expects
the final line in the form `VÝSLEDOK: <ciphertext>` ("RESULT").

| ID | Content |
|---|---|
| `P0_original` | original task without clarifications (the result is found heuristically, manual review recommended) |
| `P1_spec` | precise specification (alphabet, diacritics, spaces) + a `VÝSLEDOK:` line |
| `P2_spec_breakdown` | the same + a mandatory letter-by-letter breakdown |
| `P3_spec_answer_only` | the same, but without the procedure, result only |

`--tools on` enables the code execution tool: Claude `code_execution`, OpenAI `code_interpreter`,
Gemini `code_execution`. Whether the model actually used it is shown in the `tool_used` column.

## Error classification (two axes)

**Where the error arose** (`error_class`):
- `transcription`: the breakdown is correct, the resulting string differs from it (Gemini type),
- `execution`: an error in the computation, the result is consistent with the breakdown (GPT type, 1st word),
- `execution+transcription`,
- `unverifiable_no_breakdown`: wrong result without a complete breakdown,
- `convention:*`: the result matches a different reading of the task (space counted,
  shift restarts from +2 in every word),
- `format_fail`: the result could not be found.

**How the error can be detected without a reference** (`detectable_by`):
- `consistency_check`: comparing the breakdown with the result is enough,
- `line_recompute`: the breakdown lines need to be recomputed,
- `reference_only`: only an independent computation or reverse decryption reveals it.
