"""Grade answers with an LLM: the grading harness of "What Should an LLM Grader Be Given?".

It builds the prompt, calls the model, and reads the grade with the study's parser (output_parser.py). By default it applies the
paper's configuration guide: the rubric or the reference answer, the code prompt on code and the partial-credit prompt on short
answers, one question per call, one holistic score, and a new conversation for each answer. Reasoning is switched off with the
provider's own setting (--reasoning). The options change one setting at a time, as in the study, so the same program repeats its
comparisons with other models: the prompt, no guidance, a score per criterion, the whole exam in one call, a shared conversation.

    export LLM_API_KEY=...
    python grade.py answers.csv grades_out.csv --model MODEL --base-url https://.../v1 --reasoning '{"chat_template_kwargs": {"enable_thinking": false}}'

answers.csv has one row per answer: id, domain (code or short_answer), question, rubric, reference, answer, max_mark. Give the rubric
or the reference answer and leave the other empty. Grading whole exams or in a shared conversation also needs the column exam (the
answers of one exam share its value) and, for whole exams, question_id. Use one output file for each configuration: a run that is
started again continues the file it finds. README.md lists the settings the study used for each model.

Python 3.10 or later; no other package is needed.
"""

import argparse
import csv
import json
import os
import sys
import time
import urllib.error
import urllib.request
from string import Template

import prompts
from output_parser import parse_output

PROMPTS = ["guide", "strict", "partial_credit", "partial_credit_justified", "code_prompt"] + [f"candidate_{c}" for c in "ABCDE"]
# Claude Sonnet 4.6 was called through Anthropic's Messages API, with the JSON object that every prompt asks for set as the
# output format: a score, and for the code prompt the short statement before it.
SCORE_SCHEMA = {"type": "object", "properties": {"score": {"type": "number"}}, "required": ["score"], "additionalProperties": False}
CREDIT_SCHEMA = {"type": "object", "properties": {"credit": {"type": "string"}, "score": {"type": "number"}},
                 "required": ["credit", "score"], "additionalProperties": False}


# --------------------------------------------------------------------------------------------------------------- prompts
def _fmt(x):
    x = float(x)
    return str(int(x)) if x.is_integer() else str(x)


def _join(parts):
    return "\n\n".join(p.strip() for p in parts if p and p.strip())


def resolve(row, prompt, guidance=True):
    """The prompt for this answer. The guide uses the code prompt on code with a rubric and the partial-credit prompt otherwise.
    The prompt says how to apply the guidance, so without guidance there is nothing to apply and the model is asked for the
    score alone, as in the study."""
    if not guidance:
        return "strict"
    if prompt != "guide":
        return prompt
    return "code_prompt" if row["domain"] == "code" and (row.get("rubric") or "").strip() else "partial_credit"


def build_prompt(row, prompt="guide", guidance=True, criterion=False, first=True):
    """The message for one answer: task, guidance, question and answer, output format. In a shared conversation only the
    first message carries the task (first=False for the others)."""
    prompt = resolve(row, prompt, guidance)
    parts = [prompts.TASK[row["domain"]]] if first else []
    if guidance:
        base = "partial_credit" if prompt == "partial_credit_justified" else prompt
        if (row.get("rubric") or "").strip():
            parts.append(Template(prompts.RUBRIC[base]).safe_substitute(grounding_body=row["rubric"].strip()))
        elif (row.get("reference") or "").strip():
            block = prompts.REFERENCE["strict" if base == "strict" else "partial_credit"]
            parts.append(Template(block).safe_substitute(grounding_body=row["reference"].strip()))
    parts.append(Template(prompts.ANSWER["question"]).safe_substitute(question=row["question"].strip(), answer=row["answer"].strip()))
    output = "criterion" if criterion else prompt if prompt in prompts.OUTPUT else "holistic"
    parts.append(Template(prompts.OUTPUT[output]).safe_substitute(max=_fmt(row["max_mark"])))
    return _join(parts)


def build_exam_prompt(rows, guidance=True):
    """One message for all the answers of an exam: the task, each question with its rubric and answer, and the output format,
    which asks for one score per question_id. As in the study, the rubric is given as it is, with no request for how to apply
    it, and a reference answer is not shown."""
    segments = []
    for row in rows:
        seg = f"--- QUESTION (question_id={row['question_id']}, max_score={_fmt(row['max_mark'])}) ---\n{row['question'].strip()}"
        if guidance and (row.get("rubric") or "").strip():
            seg += f"\nRUBRIC:\n{row['rubric']}"
        segments.append(seg + f"\n\nSTUDENT ANSWER:\n{row['answer'].strip()}")
    return _join([prompts.TASK[rows[0]["domain"]], "\n\n".join(segments), prompts.OUTPUT["whole_exam"]])


# ------------------------------------------------------------------------------------------------------------------ calls
def request_body(a, messages, schema=SCORE_SCHEMA):
    """The request, in the three forms the study used.
    chat: OpenAI-compatible chat completions (DeepInfra, OpenRouter): max_tokens, temperature, top_p.
    openai: OpenAI's reasoning models (GPT-5.1): max_completion_tokens; they accept no temperature or top_p.
    anthropic: the Messages API, with the JSON output format; temperature only.
    The provider's reasoning setting (--reasoning) and any other field (--extra) are added as given."""
    if a.api == "anthropic":
        body = {"model": a.model, "max_tokens": a.max_tokens, "temperature": a.temperature, "messages": messages,
                "output_config": {"format": {"type": "json_schema", "schema": schema}}}
    elif a.api == "openai":
        body = {"model": a.model, "messages": messages, "max_completion_tokens": a.max_tokens}
    else:
        body = {"model": a.model, "messages": messages, "max_tokens": a.max_tokens, "temperature": a.temperature, "top_p": a.top_p}
    return {**body, **json.loads(a.reasoning), **json.loads(a.extra)}


def call(a, body, timeout=600, tries=8):
    """Send one request and return (the model's text, input tokens, output tokens). Rate limits, server errors and network
    failures are tried again; any other error stops the run, which continues from where it stopped when started again."""
    key = os.environ["LLM_API_KEY"]
    if a.api == "anthropic":
        url, headers = a.base_url.rstrip("/") + "/v1/messages", {"x-api-key": key, "anthropic-version": "2023-06-01"}
    else:
        url, headers = a.base_url.rstrip("/") + "/chat/completions", {"Authorization": f"Bearer {key}"}
    request = urllib.request.Request(url, data=json.dumps(body).encode("utf-8"), headers={"Content-Type": "application/json", **headers})
    for k in range(tries):
        try:
            with urllib.request.urlopen(request, timeout=timeout) as r:
                resp = json.loads(r.read().decode("utf-8"))
            break
        except urllib.error.HTTPError as e:
            if e.code not in (429, 500, 502, 503, 504, 529) or k == tries - 1:
                raise SystemExit(f"HTTP {e.code}: {e.read().decode('utf-8', 'replace')[:300]}")
        except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
            if k == tries - 1:
                raise SystemExit(f"network error: {e}")
        time.sleep(min(2 ** k, 60))
    usage = resp.get("usage", {})
    if a.api == "anthropic":
        text = "".join(b.get("text", "") for b in resp.get("content", []) if b.get("type") == "text")
        return text.strip(), usage.get("input_tokens", ""), usage.get("output_tokens", "")
    return (resp["choices"][0]["message"].get("content") or "").strip(), usage.get("prompt_tokens", ""), usage.get("completion_tokens", "")


# ----------------------------------------------------------------------------------------------------------------- grading
def clamp(score, row):
    """A score outside the scale is brought to its nearest end; an output without a score stays empty."""
    return "" if score is None else min(max(float(score), 0.0), float(row["max_mark"]))


def grade_answer(a, row):
    """One question per call, a new conversation for each answer."""
    prompt = resolve(row, a.prompt, not a.no_guidance)
    schema = CREDIT_SCHEMA if prompt in ("code_prompt", "candidate_C") else SCORE_SCHEMA
    message = build_prompt(row, a.prompt, not a.no_guidance, a.criterion)
    raw, t_in, t_out = call(a, request_body(a, [{"role": "user", "content": message}], schema))
    parsed, _ = parse_output(raw, "question_by_question", "criterion" if a.criterion else "holistic")
    return [(row, clamp(parsed["score"], row), t_in, t_out, raw)]


def grade_exam(a, rows):
    """All the answers of an exam in one call. The call's tokens and text are written on the exam's first answer."""
    raw, t_in, t_out = call(a, request_body(a, [{"role": "user", "content": build_exam_prompt(rows, not a.no_guidance)}]))
    parsed, _ = parse_output(raw, "whole_exam", "holistic")
    scores = {str(x["question_id"]): x.get("score") for x in parsed["answers"] or [] if isinstance(x, dict) and x.get("question_id") is not None}
    out = []
    for i, row in enumerate(rows):
        try:
            score = float(scores.get(str(row["question_id"])))
        except (TypeError, ValueError):
            score = None
        out.append((row, clamp(score, row), t_in if i == 0 else "", t_out if i == 0 else "", raw if i == 0 else ""))
    return out


def grade_conversation(a, rows):
    """The answers of an exam one after another in the same conversation: each request carries the earlier questions, answers
    and the model's own replies."""
    messages, out = [], []
    for i, row in enumerate(rows):
        messages.append({"role": "user", "content": build_prompt(row, a.prompt, not a.no_guidance, a.criterion, first=(i == 0))})
        raw, t_in, t_out = call(a, request_body(a, messages))
        messages.append({"role": "assistant", "content": raw})
        parsed, _ = parse_output(raw, "question_by_question", "criterion" if a.criterion else "holistic")
        out.append((row, clamp(parsed["score"], row), t_in, t_out, raw))
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("answers"), p.add_argument("output")
    p.add_argument("--model", required=True), p.add_argument("--base-url", required=True)
    p.add_argument("--api", default="chat", choices=["chat", "openai", "anthropic"], help="the form of the request (see request_body)")
    p.add_argument("--prompt", default="guide", choices=PROMPTS, help="guide: the code prompt on code, partial credit on short answers")
    p.add_argument("--no-guidance", action="store_true", help="leave out the rubric and the reference answer (the prompt then asks for the score alone)")
    p.add_argument("--criterion", action="store_true", help="ask for a score per rubric criterion and the total")
    p.add_argument("--scope", default="question", choices=["question", "exam"], help="exam: all the answers of an exam in one call")
    p.add_argument("--conversation", default="clean", choices=["clean", "shared"], help="shared: one conversation per exam")
    p.add_argument("--reverse", action="store_true", help="grade each exam's answers in the reverse order of the file")
    p.add_argument("--reasoning", default="{}", help="the provider's setting that switches reasoning off or on, as JSON")
    p.add_argument("--extra", default="{}", help="any other field of the request, as JSON (for example, the provider to route to)")
    p.add_argument("--temperature", type=float, default=0.0), p.add_argument("--top-p", type=float, default=1.0)
    p.add_argument("--max-tokens", type=int, default=4096, help="the study used 4096, and 32768 with reasoning on")
    p.add_argument("--runs", type=int, default=1, help="repeated grades per answer (the study used 5, and 3 in the validation)")
    a = p.parse_args()

    by_exam = a.scope == "exam" or a.conversation == "shared"
    if a.scope == "exam" and (a.conversation == "shared" or a.criterion or a.prompt != "guide"):
        p.error("the whole-exam prompt gives each question's rubric and asks for one score per question; it has no other variant")
    if a.api == "anthropic" and (by_exam or a.criterion or a.prompt in ("partial_credit_justified", "candidate_B")):
        p.error("with the Messages API the study graded one question per call, with prompts that ask for the score only")
    if "LLM_API_KEY" not in os.environ:
        p.error("set the provider's key in the environment variable LLM_API_KEY")
    for option in ("reasoning", "extra"):
        try:
            assert isinstance(json.loads(getattr(a, option)), dict)
        except (ValueError, AssertionError):
            p.error(f"--{option} must be a JSON object, for example '{{\"reasoning_effort\": \"none\"}}'")

    with open(a.answers, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if by_exam:                                              # one unit of work per exam, in the order of the file
        if "exam" not in rows[0] or (a.scope == "exam" and "question_id" not in rows[0]):
            p.error("answers.csv needs the column exam (and question_id for whole exams)")
        units = {}
        for row in rows:
            units.setdefault(row["exam"], []).append(row)
        units = [list(reversed(u)) if a.reverse else u for u in units.values()]
        if any(len({row["domain"] for row in u}) > 1 for u in units):   # one task block per call or conversation
            p.error("the answers of an exam must be of one type (code or short_answer): the study graded the code answers of each exam")
    else:
        units = [[row] for row in rows]

    done = set()
    if os.path.exists(a.output):                             # an interrupted run continues where it stopped
        with open(a.output, newline="", encoding="utf-8") as f:
            done = {(r["id"], r["run"]) for r in csv.DictReader(f)}
    new = not os.path.exists(a.output)
    with open(a.output, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["id", "run", "score", "max_mark", "input_tokens", "output_tokens", "raw"])
        for n, unit in enumerate(units, 1):
            for run in range(a.runs):
                if all((row["id"], str(run)) in done for row in unit):
                    continue
                graded = grade_exam(a, unit) if a.scope == "exam" else grade_conversation(a, unit) if by_exam else grade_answer(a, unit[0])
                for row, score, t_in, t_out, raw in graded:
                    w.writerow([row["id"], run, score, row["max_mark"], t_in, t_out, raw])
                f.flush()
            if n % 25 == 0 or n == len(units):
                print(f"{n} of {len(units)} {'exams' if by_exam else 'answers'}", file=sys.stderr)


if __name__ == "__main__":
    main()
