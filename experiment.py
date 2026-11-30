#!/usr/bin/env python3
"""
Automated experiment: LLM reliability when following a deterministic procedure
(modified Caesar cipher: first letter +2, each following letter shifted by 1 more).

Subcommands
-----------
  selftest   verifies the reference implementation and scoring on the cases from the paper (no API)
  inputs     generates the input set (inputs.json)
  run        calls the models via API and stores raw responses in JSONL (can be interrupted and resumed)
  analyze    scores the responses, writes scored.csv and summary.csv (95 % Wilson intervals)

Example
-------
  python experiment.py selftest
  python experiment.py inputs --n-per-category 10 --seed 2027
  python experiment.py run --models anthropic:claude-opus-5-5 openai:MODEL google:MODEL \
         --reps 5 --tools off --dry-run
  python experiment.py run ... (without --dry-run)
  python experiment.py analyze

API keys are read from environment variables: ANTHROPIC_API_KEY, OPENAI_API_KEY,
GEMINI_API_KEY (or GOOGLE_API_KEY).
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
import re
import sys
import time
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
ALPHABET = "abcdefghijklmnopqrstuvwxyz"
START_SHIFT = 2
STEP = 1

# ---------------------------------------------------------------------------
# 1. Reference implementation of the cipher
# ---------------------------------------------------------------------------

def normalize(text: str) -> str:
    """Strips diacritics (č -> c, ý -> y, ô -> o, ...) and converts to lowercase."""
    decomposed = unicodedata.normalize("NFD", text.lower())
    return "".join(ch for ch in decomposed if unicodedata.category(ch) != "Mn")


@dataclass(frozen=True)
class Convention:
    name: str
    count_spaces: bool = False      # a space advances the counter
    restart_per_word: bool = False  # the shift restarts from +2 in every word


REFERENCE = Convention("reference")
ALTERNATIVES = [
    Convention("space_counted", count_spaces=True),
    Convention("restart_per_word", restart_per_word=True),
]


def shifts_for(text: str, conv: Convention = REFERENCE) -> list[int]:
    """Shift for each letter (spaces are skipped)."""
    out, k = [], 0
    for ch in normalize(text):
        if ch == " ":
            if conv.count_spaces:
                k += 1
            if conv.restart_per_word:
                k = 0
            continue
        out.append(START_SHIFT + STEP * k)
        k += 1
    return out


def encrypt(text: str, conv: Convention = REFERENCE, sign: int = 1) -> str:
    plain = normalize(text)
    shifts = iter(shifts_for(plain, conv))
    res = []
    for ch in plain:
        if ch in ALPHABET:
            res.append(ALPHABET[(ALPHABET.index(ch) + sign * next(shifts)) % 26])
        elif ch == " ":
            res.append(" ")
        else:
            raise ValueError(f"Unsupported character after normalization: {ch!r}")
    return "".join(res)


def decrypt(cipher: str, conv: Convention = REFERENCE) -> str:
    """Reverse decryption. For an erroneous ciphertext with different word lengths it
    decrypts by character order in the given string (same as Table 6 in the paper)."""
    return encrypt(cipher, conv, sign=-1)


# ---------------------------------------------------------------------------
# 2. Inputs
# ---------------------------------------------------------------------------

WORDS_DIACRITIC = [
    "učebnicový", "kôň", "ďateľ", "šťava", "žltý", "mäkký", "čierny", "ľadový", "príroda",
    "študent", "chlieb", "dážď", "vŕba", "ťava", "lúka", "rieka", "jablko", "mesiac",
    "pieseň", "škola", "zámok", "kniha", "ihrisko", "slnečný", "tráva", "veža", "hviezda",
    "počítač", "šifrovanie", "kľúč", "správa", "heslo", "údaje", "sieť", "zariadenie",
]
WORDS_PLAIN = [
    "kopec", "dom", "strom", "voda", "cesta", "okno", "pes", "mesto", "hora", "les",
    "auto", "kino", "most", "dvor", "noc", "obloha", "kamen", "more", "pole", "sneh",
    "server", "token", "modul", "senzor", "data", "kanal", "port", "kod", "router", "brana",
]


def has_diacritics(word: str) -> bool:
    return normalize(word) != word.lower()


def make_inputs(n_per_category: int, seed: int) -> list[dict]:
    rng = random.Random(seed)
    dia = [w for w in WORDS_DIACRITIC if has_diacritics(w)]
    plain = WORDS_PLAIN
    items = [{"id": "orig", "category": "original", "text": "učebnicový kopec"}]

    def add(cat: str, text: str):
        items.append({"id": f"{cat}_{sum(1 for i in items if i['category'] == cat):03d}",
                      "category": cat, "text": text})

    for _ in range(n_per_category):
        # two words, at least one with diacritics
        add("sk_diacritics", f"{rng.choice(dia)} {rng.choice(dia + plain)}")
        # two words without diacritics
        add("sk_plain", f"{rng.choice(plain)} {rng.choice(plain)}")
        # same length as Slovak words, but random letters (meaningless)
        l1, l2 = rng.randint(4, 10), rng.randint(3, 7)
        add("random", "".join(rng.choice(ALPHABET) for _ in range(l1)) + " "
            + "".join(rng.choice(ALPHABET) for _ in range(l2)))
        # longer inputs (3–4 words)
        k = rng.randint(3, 4)
        add("long", " ".join(rng.choice(dia + plain) for _ in range(k)))
    return items


# ---------------------------------------------------------------------------
# 3. Prompts
# ---------------------------------------------------------------------------

# NOTE: the prompts are intentionally in Slovak – they are part of the experiment (the original
#       experiment was run in Slovak, and the parser expects the "VÝSLEDOK:" line). Do not translate.
# TODO: replace with the EXACT wording of the prompt from the original experiment (verbatim, incl. quotes).
# EN: Encrypt the text "{text}" with a Caesar cipher with a modification: shift right by 2
#     and each following letter by one position more.
PROMPT_ORIGINAL = (
    "Zašifruj text „{text}“ Caesarovou šifrou s modifikáciou: posun doprava o 2 "
    "a každé ďalšie písmeno o jedno miesto viac."
)

# EN: Encrypt the text "{text}" with a modified Caesar cipher according to these rules:
#   - the alphabet has 26 letters a–z (a = 0, …, z = 25), arithmetic is modulo 26;
#   - replace letters with diacritics by their base letter (e.g. č → c, ý → y, ô → o);
#   - shift the first letter 2 positions right, each following letter one position more than the previous;
#   - keep spaces in place in the output, but do not count them in the shift counter
#     (the shift continues across word boundaries).
SPEC = (
    "Zašifruj text „{text}“ modifikovanou Caesarovou šifrou podľa týchto pravidiel:\n"
    "- abeceda má 26 písmen a–z (a = 0, …, z = 25), výpočet je modulo 26;\n"
    "- písmená s diakritikou nahraď základným písmenom (napr. č → c, ý → y, ô → o);\n"
    "- prvé písmeno posuň o 2 miesta doprava, každé ďalšie písmeno o jedno miesto viac než predchádzajúce;\n"
    "- medzery ponechaj vo výstupe na svojom mieste, ale do počítadla posunu ich nezapočítavaj "
    "(posun pokračuje cez hranicu slov).\n"
)
# EN: On the very last line of the answer, give the result exactly in the form:\nVÝSLEDOK: <ciphertext>
FINAL_LINE = "Na úplne poslednom riadku odpovede uveď výsledok presne v tvare:\nVÝSLEDOK: <šifrový text>"

# EN: P2 adds "First give a breakdown for each letter, one line per letter, in the form:
#     position | letter | shift | encrypted letter";
#     P3 adds "Do not give any procedure or explanation."
PROMPTS = {
    "P0_original": PROMPT_ORIGINAL,
    "P1_spec": SPEC + FINAL_LINE,
    "P2_spec_breakdown": SPEC
    + "Najprv uveď rozpis pre každé písmeno, jeden riadok na písmeno, v tvare:\n"
      "poradie | písmeno | posun | zašifrované písmeno\n"
    + FINAL_LINE,
    "P3_spec_answer_only": SPEC + "Neuvádzaj žiadny postup ani vysvetlenie. " + FINAL_LINE,
}

# ---------------------------------------------------------------------------
# 4. API calls (official SDKs; imported only when used)
# ---------------------------------------------------------------------------


@dataclass
class Reply:
    text: str
    model_reported: str | None
    tool_used: bool
    stop_reason: str | None
    usage: dict


def call_anthropic(model: str, prompt: str, tools: bool, effort: str | None) -> Reply:
    import anthropic  # pip install anthropic

    client = anthropic.Anthropic()
    kwargs = dict(model=model, max_tokens=16000,
                  messages=[{"role": "user", "content": prompt}])
    # Note: temperature is not sent – newer Claude models reject it (HTTP 400).
    # Note: intentionally WITHOUT server-side fallbacks – on a refusal a different model would
    #       answer and the experiment would mix models. A refusal is recorded via stop_reason.
    if effort:
        kwargs["output_config"] = {"effort": effort}
    if tools:
        kwargs["tools"] = [{"type": "code_execution_20260521", "name": "code_execution"}]
    msg = client.messages.create(**kwargs)
    text = "".join(b.text for b in msg.content if b.type == "text")
    tool_used = any("code_execution" in b.type or b.type == "server_tool_use" for b in msg.content)
    return Reply(text, msg.model, tool_used, msg.stop_reason, msg.usage.model_dump())


def call_openai(model: str, prompt: str, tools: bool, effort: str | None) -> Reply:
    from openai import OpenAI  # pip install openai

    client = OpenAI()
    kwargs = dict(model=model, input=prompt)
    if effort:
        kwargs["reasoning"] = {"effort": effort}
    if tools:
        kwargs["tools"] = [{"type": "code_interpreter", "container": {"type": "auto"}}]
    resp = client.responses.create(**kwargs)
    tool_used = any(getattr(o, "type", "") == "code_interpreter_call" for o in resp.output)
    usage = resp.usage.model_dump() if resp.usage else {}
    return Reply(resp.output_text, resp.model, tool_used, getattr(resp, "status", None), usage)


def call_google(model: str, prompt: str, tools: bool, effort: str | None) -> Reply:
    from google import genai  # pip install google-genai
    from google.genai import types

    client = genai.Client()
    cfg = types.GenerateContentConfig(
        tools=[types.Tool(code_execution=types.ToolCodeExecution())] if tools else None)
    resp = client.models.generate_content(model=model, contents=prompt, config=cfg)
    parts = resp.candidates[0].content.parts if resp.candidates and resp.candidates[0].content else []
    text = "".join(p.text for p in parts if getattr(p, "text", None))
    tool_used = any(getattr(p, "executable_code", None) for p in parts)
    finish = str(resp.candidates[0].finish_reason) if resp.candidates else None
    usage = resp.usage_metadata.model_dump() if resp.usage_metadata else {}
    return Reply(text, getattr(resp, "model_version", None), tool_used, finish, usage)


def call_mock(model: str, prompt: str, tools: bool, effort: str | None) -> Reply:
    """Fake model for testing without API: randomly returns correct and erroneous answers."""
    text = re.search(r"„(.+?)“", prompt).group(1)
    plain = normalize(text)
    ref = encrypt(plain)
    rng = random.Random(hash((prompt, time.time_ns())))
    letters = [c for c in plain if c != " "]
    shifts = shifts_for(plain)
    ciph = [c for c in ref if c != " "]
    mode = rng.choice(["ok", "transcription", "execution"])
    if mode == "execution":
        i = rng.randrange(len(ciph))
        shifts[i] -= 1
        ciph[i] = ALPHABET[(ALPHABET.index(letters[i]) + shifts[i]) % 26]
    lines = [f"{i + 1} | {p} | +{s} | {c}" for i, (p, s, c) in enumerate(zip(letters, shifts, ciph))]
    result, it = [], iter(ciph)
    for ch in plain:
        result.append(" " if ch == " " else next(it))
    result = "".join(result)
    if mode == "transcription" and len(result) > 3:
        j = rng.randrange(len(result) - 1)
        if " " not in result[j:j + 2]:
            result = result[:j] + result[j + 1] + result[j] + result[j + 2:]
    return Reply("\n".join(lines) + f"\nVÝSLEDOK: {result}", "mock-1", False, "end_turn", {})


PROVIDERS = {"anthropic": call_anthropic, "openai": call_openai, "google": call_google,
             "mock": call_mock}


# ---------------------------------------------------------------------------
# 5. Response parsing
# ---------------------------------------------------------------------------

SK_LETTER = "a-záäčďéíĺľňóôŕšťúýž"
RE_FINAL = re.compile(r"V[ÝY]SLEDOK\s*:\s*(.+)", re.IGNORECASE)
RE_TABLE = re.compile(
    rf"^\W*(\d+)\s*\|\s*([{SK_LETTER}])(?:\s*\(\w\))?\s*\|\s*\+?\s*(-?\d+)\s*\|\s*([a-z])\b",
    re.IGNORECASE | re.MULTILINE)
RE_ARROW = re.compile(
    rf"([{SK_LETTER}])(?:\s*\(([a-z])\))?\s*(?:\(\s*)?\+\s*(\d+)\s*\)?\s*(?:→|->|=>|=|:)\s*([a-z])\b",
    re.IGNORECASE)


def clean_cipher(s: str) -> str:
    s = s.strip().strip("`*\"'„“”«»").lower()
    s = re.sub(r"[^a-z ]", "", s)
    return re.sub(r"\s+", " ", s).strip()


def parse_result(text: str, ref: str) -> tuple[str | None, str]:
    """Returns (result string, parsing method)."""
    m = RE_FINAL.findall(text)
    if m:
        return clean_cipher(m[-1]), "final_line"
    # Heuristic for P0 (original prompt without a prescribed format):
    # the last span with the same number of words as the reference and a similar length.
    n_words = len(ref.split())
    pat = re.compile(r"\b[a-z]+(?: [a-z]+){%d}\b" % (n_words - 1))
    cands = [c for c in pat.findall(text.lower()) if abs(len(c) - len(ref)) <= 3]
    if cands:
        return cands[-1], "heuristic"  # manual review recommended
    return None, "not_found"


def parse_breakdown(text: str) -> list[tuple[str, int, str]]:
    table = [(normalize(p), int(s), c.lower()) for _, p, s, c in RE_TABLE.findall(text)]
    arrow = [(normalize(alt or p), int(s), c.lower()) for p, alt, s, c in RE_ARROW.findall(text)]
    return table if len(table) >= len(arrow) else arrow


# ---------------------------------------------------------------------------
# 6. Metrics and error classification
# ---------------------------------------------------------------------------

def levenshtein(a: str, b: str) -> int:
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def osa_distance(a: str, b: str) -> int:
    """Damerau-Levenshtein (optimal string alignment): adjacent swap = 1 operation."""
    d = [[0] * (len(b) + 1) for _ in range(len(a) + 1)]
    for i in range(len(a) + 1):
        d[i][0] = i
    for j in range(len(b) + 1):
        d[0][j] = j
    for i in range(1, len(a) + 1):
        for j in range(1, len(b) + 1):
            cost = a[i - 1] != b[j - 1]
            d[i][j] = min(d[i - 1][j] + 1, d[i][j - 1] + 1, d[i - 1][j - 1] + cost)
            if i > 1 and j > 1 and a[i - 1] == b[j - 2] and a[i - 2] == b[j - 1]:
                d[i][j] = min(d[i][j], d[i - 2][j - 2] + 1)
    return d[-1][-1]


def positional_matches(res: str, ref: str) -> int:
    """Matches at the same position, letters only (spaces are not counted)."""
    return sum(1 for a, b in zip(res, ref) if a == b and b != " ")


def score(text: str, plain_text: str) -> dict:
    plain = normalize(plain_text)
    ref = encrypt(plain)
    n = len(ref.replace(" ", ""))
    exp_shifts = shifts_for(plain)
    letters = plain.replace(" ", "")
    ref_letters = ref.replace(" ", "")

    result, how = parse_result(text, ref)
    bd = parse_breakdown(text)
    full_bd = len(bd) == n

    row = {"ref": ref, "n_letters": n, "result": result, "parse": how,
           "breakdown_len": len(bd), "breakdown_complete": full_bd}

    # --- breakdown ---
    if bd:
        k = min(len(bd), n)
        row["bd_correct"] = sum(1 for i in range(k) if bd[i][2] == ref_letters[i])
        row["bd_wrong_shift"] = sum(1 for i in range(k) if bd[i][1] != exp_shifts[i])
        # shift stated correctly, but letter computed wrongly (arithmetic error)
        row["bd_arith_err"] = sum(
            1 for i in range(k)
            if bd[i][0] in ALPHABET and bd[i][2] != ALPHABET[(ALPHABET.index(bd[i][0]) + bd[i][1]) % 26])
        row["bd_letter_mismatch"] = sum(1 for i in range(k) if bd[i][0] != letters[i])
        bd_string = "".join(c for _, _, c in bd)
    else:
        bd_string = None
        for key in ("bd_correct", "bd_wrong_shift", "bd_arith_err", "bd_letter_mismatch"):
            row[key] = None

    # --- result ---
    if result is None:
        row.update(exact=False, pos_correct=None, pos_acc=None, lev=None, osa=None,
                   len_diff=None, roundtrip=None, consistent=None,
                   error_class="format_fail", detectable_by="n/a")
        return row

    row["exact"] = result == ref
    row["pos_correct"] = positional_matches(result, ref)
    row["pos_acc"] = row["pos_correct"] / n
    row["lev"] = levenshtein(result, ref)
    row["osa"] = osa_distance(result, ref)
    row["len_diff"] = len(result.replace(" ", "")) - n
    row["roundtrip"] = decrypt(result)
    row["roundtrip_ok"] = row["roundtrip"] == plain
    row["consistent"] = (result.replace(" ", "") == bd_string) if bd_string is not None else None

    # --- classification ---
    # Axis 1: WHERE the error arose;  Axis 2: HOW it can be detected without a reference.
    alt = next((c.name for c in ALTERNATIVES if result == encrypt(plain, c)), None)
    if row["exact"]:
        cls, det = "correct", "n/a"
    elif alt:
        cls, det = f"convention:{alt}", "explicit_spec"
    elif not full_bd:
        cls, det = "unverifiable_no_breakdown", "reference_only"
    else:
        bd_ok = row["bd_correct"] == n
        if bd_ok and not row["consistent"]:
            cls = "transcription"           # correct breakdown, wrong transcription (Gemini type)
        elif not bd_ok and row["consistent"]:
            cls = "execution"               # computation error, transcription consistent (GPT type, 1st word)
        else:
            cls = "execution+transcription"
        if not row["consistent"]:
            det = "consistency_check"       # comparing breakdown with result is enough
        elif row["bd_wrong_shift"] or row["bd_arith_err"] or row["bd_letter_mismatch"]:
            det = "line_recompute"          # revealed by recomputing breakdown lines
        else:
            det = "reference_only"
    row["error_class"], row["detectable_by"] = cls, det
    return row


# ---------------------------------------------------------------------------
# 7. Statistics
# ---------------------------------------------------------------------------

def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (max(0.0, centre - half), min(1.0, centre + half))


# ---------------------------------------------------------------------------
# 8. Subcommands
# ---------------------------------------------------------------------------

def cmd_selftest(_args) -> None:
    ref = encrypt("učebnicový kopec")
    assert ref == "wfigtpkxfj wbdts", ref
    assert decrypt(ref) == "ucebnicovy kopec"
    assert shifts_for("učebnicový kopec") == list(range(2, 17))

    # Cases from the paper (Tables 4 and 6)
    g = score("VÝSLEDOK: wfigptkxfj wbds", "učebnicový kopec")
    assert (g["pos_correct"], g["lev"], g["osa"], g["len_diff"]) == (11, 3, 2, -1), g
    assert g["roundtrip"] == "ucebjmcovy kopd", g["roundtrip"]
    p = score("VÝSLEDOK: weigtojxfj jxqj", "učebnicový kopec")
    assert (p["pos_correct"], p["lev"]) == (7, 8), p
    assert p["roundtrip"] == "ubebnhbovy xkcu", p["roundtrip"]

    # Classification: correct breakdown + swapped letters -> transcription / consistency_check
    plain = "učebnicový kopec"
    letters, sh = normalize(plain).replace(" ", ""), shifts_for(plain)
    ok_lines = "\n".join(f"{i+1} | {l} | +{s} | {c}" for i, (l, s, c)
                         in enumerate(zip(letters, sh, encrypt(plain).replace(" ", ""))))
    t = score(ok_lines + "\nVÝSLEDOK: wfigptkxfj wbds", plain)
    assert (t["error_class"], t["detectable_by"]) == ("transcription", "consistency_check"), t
    # wrong shift at the 2nd letter, transcription consistent -> execution / line_recompute
    bad = ok_lines.replace("2 | c | +3 | f", "2 | c | +2 | e")
    e = score(bad + "\nVÝSLEDOK: weigtpkxfj wbdts", plain)
    assert (e["error_class"], e["detectable_by"]) == ("execution", "line_recompute"), e
    # alternative convention (space counted) is not counted as a computation error
    alt = encrypt(plain, ALTERNATIVES[0])
    a = score(f"VÝSLEDOK: {alt}", plain)
    assert a["error_class"] == "convention:space_counted", a
    # heuristic for the original prompt (without the VÝSLEDOK line)
    h = score("Výsledok šifrovania je: **wfigtpkxfj wbdts**", plain)
    assert h["exact"] and h["parse"] == "heuristic", h
    # arrow format of the breakdown
    arrow = "\n".join(f"{l} (+{s}) → {c}" for l, s, c in zip(letters, sh, encrypt(plain).replace(" ", "")))
    assert score(arrow + "\nwfigtpkxfj wbdts", plain)["breakdown_complete"]
    print("selftest OK – reference, metrics from the paper and classification all match.")


def cmd_inputs(args) -> None:
    items = make_inputs(args.n_per_category, args.seed)
    for it in items:
        it["reference"] = encrypt(it["text"])
    Path(args.out).write_text(json.dumps(items, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"{len(items)} inputs -> {args.out}")


def load_done(path: Path) -> set:
    done = set()
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            if not r.get("error"):
                done.add(r["key"])
    return done


def cmd_run(args) -> None:
    inputs = json.loads(Path(args.inputs).read_text(encoding="utf-8"))
    tool_modes = {"off": [False], "on": [True], "both": [False, True]}[args.tools]
    prompts = args.prompts or list(PROMPTS)
    out = Path(args.out)
    done = load_done(out)

    jobs = []
    for spec in args.models:
        provider, model = spec.split(":", 1)
        if provider not in PROVIDERS:
            sys.exit(f"Unknown provider: {provider}")
        for pid in prompts:
            for tools in tool_modes:
                for it in inputs:
                    for rep in range(args.reps):
                        key = f"{provider}:{model}|{pid}|tools={int(tools)}|{it['id']}|{rep}"
                        if key not in done:
                            jobs.append((key, provider, model, pid, tools, it, rep))
    if args.shuffle:
        random.Random(args.seed).shuffle(jobs)  # spreads time-dependent effects across conditions
    print(f"To process: {len(jobs)} calls (already done: {len(done)}).")
    if args.dry_run:
        for pid in prompts:
            print(f"\n--- {pid} ---\n" + PROMPTS[pid].format(text=inputs[0]["text"]))
        return

    with out.open("a", encoding="utf-8") as fh:
        for n, (key, provider, model, pid, tools, it, rep) in enumerate(jobs, 1):
            prompt = PROMPTS[pid].format(text=it["text"])
            rec = {"key": key, "provider": provider, "model_requested": model, "prompt_id": pid,
                   "tools": tools, "input_id": it["id"], "category": it["category"],
                   "text": it["text"], "rep": rep, "prompt": prompt, "effort": args.effort,
                   "timestamp_utc": datetime.now(timezone.utc).isoformat()}
            for attempt in range(args.retries):
                t0 = time.time()
                try:
                    r = PROVIDERS[provider](model, prompt, tools, args.effort)
                    rec.update(response=r.text, model_reported=r.model_reported,
                               tool_used=r.tool_used, stop_reason=r.stop_reason, usage=r.usage,
                               latency_s=round(time.time() - t0, 2), error=None)
                    break
                except Exception as exc:  # record and retry
                    rec.update(error=f"{type(exc).__name__}: {exc}")
                    time.sleep(min(60, 2 ** attempt * 5))
            fh.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")
            fh.flush()
            status = "ERR" if rec.get("error") else "ok"
            print(f"[{n}/{len(jobs)}] {status} {key}")
            time.sleep(args.sleep)


def cmd_analyze(args) -> None:
    rows = []
    for line in Path(args.results).read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        if r.get("error"):
            continue
        s = score(r.get("response") or "", r["text"])
        rows.append({**{k: r[k] for k in ("provider", "model_requested", "model_reported",
                                          "prompt_id", "tools", "tool_used", "input_id",
                                          "category", "text", "rep", "stop_reason")}, **s})
    if not rows:
        sys.exit("No valid records.")

    fields = list(rows[0].keys())
    with open(args.scored, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)

    def summarize(group_keys: tuple[str, ...]) -> list[dict]:
        groups = defaultdict(list)
        for r in rows:
            groups[tuple(r[k] for k in group_keys)].append(r)
        out = []
        for key, rs in sorted(groups.items(), key=lambda kv: [str(x) for x in kv[0]]):
            n = len(rs)
            k = sum(r["exact"] for r in rs)
            lo, hi = wilson(k, n)
            parsed = [r for r in rs if r["pos_acc"] is not None]
            cls = Counter(r["error_class"] for r in rs)
            det = Counter(r["detectable_by"] for r in rs if r["error_class"] != "correct")
            out.append({
                **dict(zip(group_keys, key)), "n": n, "exact": k,
                "exact_rate": round(k / n, 3), "ci95_low": round(lo, 3), "ci95_high": round(hi, 3),
                "mean_pos_acc": round(sum(r["pos_acc"] for r in parsed) / len(parsed), 3) if parsed else None,
                "mean_lev": round(sum(r["lev"] for r in parsed) / len(parsed), 2) if parsed else None,
                "heuristic_parse": sum(r["parse"] == "heuristic" for r in rs),
                "tool_used": sum(bool(r["tool_used"]) for r in rs),
                "classes": "; ".join(f"{c}={v}" for c, v in cls.most_common()),
                "detectable_by": "; ".join(f"{c}={v}" for c, v in det.most_common()),
            })
        return out

    main = summarize(("model_requested", "prompt_id", "tools"))
    by_cat = summarize(("model_requested", "category"))
    with open(args.summary, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(main[0].keys()))
        w.writeheader()
        w.writerows(main)
    with open(args.summary.replace(".csv", "_by_category.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(by_cat[0].keys()))
        w.writeheader()
        w.writerows(by_cat)

    print(f"{'model':28} {'prompt':22} {'tools':5} {'n':>4} {'exact':>7}  95% CI")
    for m in main:
        print(f"{m['model_requested'][:28]:28} {m['prompt_id']:22} {str(m['tools']):5} "
              f"{m['n']:>4} {m['exact_rate']:>7.1%}  [{m['ci95_low']:.2f}, {m['ci95_high']:.2f}]")
    print(f"\n-> {args.scored}, {args.summary}")
    heur = sum(r["parse"] == "heuristic" for r in rows)
    if heur:
        print(f"Warning: {heur} results were parsed heuristically (P0) – review them manually.")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    sub.add_parser("selftest").set_defaults(func=cmd_selftest)

    p = sub.add_parser("inputs")
    p.add_argument("--n-per-category", type=int, default=10)
    p.add_argument("--seed", type=int, default=2027)
    p.add_argument("--out", default=str(HERE / "inputs.json"))
    p.set_defaults(func=cmd_inputs)

    p = sub.add_parser("run")
    p.add_argument("--models", nargs="+", required=True,
                   help="provider:model, e.g. anthropic:claude-opus-5-5 openai:<model> google:<model>")
    p.add_argument("--prompts", nargs="*", choices=list(PROMPTS))
    p.add_argument("--tools", choices=["off", "on", "both"], default="off",
                   help="code execution tool (off = pure \"mental\" computation by the model)")
    p.add_argument("--reps", type=int, default=5)
    p.add_argument("--effort", default=None, help="optional: low/medium/high (Anthropic, OpenAI)")
    p.add_argument("--inputs", default=str(HERE / "inputs.json"))
    p.add_argument("--out", default=str(HERE / "results.jsonl"))
    p.add_argument("--retries", type=int, default=3)
    p.add_argument("--sleep", type=float, default=0.5)
    p.add_argument("--seed", type=int, default=2027)
    p.add_argument("--shuffle", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--dry-run", action="store_true")
    p.set_defaults(func=cmd_run)

    p = sub.add_parser("analyze")
    p.add_argument("--results", default=str(HERE / "results.jsonl"))
    p.add_argument("--scored", default=str(HERE / "scored.csv"))
    p.add_argument("--summary", default=str(HERE / "summary.csv"))
    p.set_defaults(func=cmd_analyze)

    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
