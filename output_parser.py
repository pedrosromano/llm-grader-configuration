"""The output parser of the study: it reads the grade in a model's raw output and reports whether one was found.

An output without a grade is never read as zero: the score stays None and parse_ok is False.

Layers, most reliable first:
  1. the first balanced JSON object, parsed leniently (JSON, then JSON without trailing commas, then Python literals);
  2. for one holistic score, patterns anchored to a score, grade or mark ("score: N", "score is N", "N/M", "N out of M"),
     so that a stray number in a sentence does not count.
Criterion scoring takes the model's total, or the sum of its criterion scores when the total is missing. Whole-exam grading
returns the list of answers.
"""

from __future__ import annotations

import ast
import json
import re

NUM = r"-?\d+(?:\.\d+)?"


def _strip_thinking(s: str) -> str:
    s = re.sub(r"<think>.*?</think>", "", s, flags=re.S | re.I)
    s = re.sub(r"<\|?thinking\|?>.*?<\|?/?thinking\|?>", "", s, flags=re.S | re.I)
    return s


def _drop_ellipsis(v):
    """A model may write a literal `...` (as in "criteria": [...]); ast.literal_eval turns it into Ellipsis. Drop it."""
    if isinstance(v, dict):
        return {k: _drop_ellipsis(x) for k, x in v.items() if x is not Ellipsis}
    if isinstance(v, list):
        return [_drop_ellipsis(x) for x in v if x is not Ellipsis]
    return v


def _loads_lenient(s: str):
    """json.loads, then without trailing commas, then ast.literal_eval (single quotes, Python literals)."""
    try:
        return json.loads(s)
    except (json.JSONDecodeError, TypeError, RecursionError):
        pass
    fixed = re.sub(r",\s*([}\]])", r"\1", s)
    try:
        return json.loads(fixed)
    except (json.JSONDecodeError, TypeError, RecursionError):
        pass
    try:
        v = _drop_ellipsis(ast.literal_eval(s))
        return v if isinstance(v, dict) else None
    except Exception:                                   # any failure means it is not a JSON object
        return None


def _iter_json_objects(text: str):
    """Yield balanced {...} substrings (braces inside strings do not count)."""
    i, n = 0, len(text)
    while i < n:
        if text[i] == "{":
            depth, in_str, esc = 0, False, False
            for j in range(i, n):
                c = text[j]
                if in_str:
                    if esc:
                        esc = False
                    elif c == "\\":
                        esc = True
                    elif c == '"':
                        in_str = False
                elif c == '"':
                    in_str = True
                elif c == "{":
                    depth += 1
                elif c == "}":
                    depth -= 1
                    if depth == 0:
                        yield text[i:j + 1]
                        i = j
                        break
        i += 1


def _first_json(text: str) -> dict | None:
    t = re.sub(r"```(?:json)?", "", _strip_thinking(text or ""))
    for cand in _iter_json_objects(t):
        obj = _loads_lenient(cand)
        if isinstance(obj, dict):
            return obj
    return None


def _keyed_json(text: str, key: str) -> dict | None:
    """The last JSON object that starts with the given key, scanned from its own opening brace. Used when the general scan
    fails because code quoted in the model's analysis (unbalanced braces or quotes) swallows the final answer object."""
    t = re.sub(r"```(?:json)?", "", _strip_thinking(text or ""))
    for m in reversed(list(re.finditer(r'\{\s*["\']' + key + r'["\']', t))):
        for cand in _iter_json_objects(t[m.start():]):
            obj = _loads_lenient(cand)
            if isinstance(obj, dict):
                return obj
            break                                       # only the object that starts at this brace
    return None


def _num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def _holistic_fallback(raw: str) -> float | None:
    t = _strip_thinking(raw or "")
    pats = [
        rf'["\']?(?:total|score|grade|mark|nota)["\']?\s*[:=]\s*["\']?({NUM})',  # score: N / "total": N
        rf'(?:score|grade|mark|nota)\s+(?:is|of|=|:)\s*({NUM})',                 # score is/of N
        rf'({NUM})\s*(?:/|out of)\s*\d+(?:\.\d+)?\s*(?:marks?|points?)?',         # N/M, N out of M
    ]
    for p in pats:
        m = re.search(p, t, re.I)
        if m:
            return _num(m.group(1))
    return None


def parse_output(raw: str, scope: str = "question_by_question", decomposition: str = "holistic") -> tuple[dict, bool]:
    """Parse an output for the prompt's scope ("question_by_question" or "whole_exam") and decomposition ("holistic" or
    "criterion"). Returns ({score, per_criterion, answers}, parse_ok)."""
    out = {"score": None, "per_criterion": None, "answers": None}
    obj = _first_json(raw or "")

    if scope == "whole_exam":
        answers = obj.get("answers") if isinstance(obj, dict) else None
        if not (isinstance(answers, list) and answers):           # fallback: the final {"answers": ...}
            kobj = _keyed_json(raw or "", "answers")
            answers = kobj.get("answers") if isinstance(kobj, dict) else None
        if isinstance(answers, list) and answers:
            out["answers"] = answers
            return out, True
        return out, False

    if decomposition == "criterion":
        if isinstance(obj, dict):
            crits = obj.get("criteria") if isinstance(obj.get("criteria"), list) else None
            total = _num(obj.get("total"))
            if total is None and crits:                 # sum the criterion scores
                vals = [_num(c.get("score")) for c in crits if isinstance(c, dict)]
                vals = [v for v in vals if v is not None]
                total = sum(vals) if vals else None
            out["per_criterion"] = crits
            out["score"] = total
            if total is not None:
                return out, True
        out["score"] = _holistic_fallback(raw)          # no JSON: a total written in the text, as a last resort
        return out, out["score"] is not None

    if isinstance(obj, dict):                           # holistic
        s = _num(obj.get("score"))
        if s is None:
            s = _num(obj.get("total"))                  # the model may have written "total"
        if s is not None:
            out["score"] = s
            return out, True
    out["score"] = _holistic_fallback(raw)
    return out, out["score"] is not None


def parse_rate(parse_ok_flags) -> float:
    """Share of outputs with a readable grade."""
    flags = list(parse_ok_flags)
    return round(sum(1 for f in flags if f) / len(flags), 4) if flags else 0.0
