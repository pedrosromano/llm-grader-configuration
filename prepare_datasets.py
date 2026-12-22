"""Prepare the public datasets of the study as answers files for grade.py, with the questions, guidance, answers and human
marks exactly as the study used them.

    python prepare_datasets.py mohler    PATH/mohler_dataset_edited.csv
    python prepare_datasets.py semeval   PATH/semeval-5way              (the unzipped semeval-5way.zip)
    python prepare_datasets.py riayn     PATH/RubricEval/dsa_data
    python prepare_datasets.py saf       PATH                           (the folder with the four parquet files)
    python prepare_datasets.py harmogenr PATH                           (the folder with the csv files of version 2.0)

It writes answers_<dataset>.csv with the columns id, question_id, domain, question, rubric, reference, answer, max_mark and
human_mark. id is the item_id of grades.csv.gz, so new grades can be set beside those of the study. Only the answers graded in
the study are kept (all of Mohler, RIAYN and HARMOGEN-R, and the 800 SemEval and 300 SAF answers drawn for it); --all keeps
every answer of the dataset. README.md says where each dataset is published.

Python 3.10 or later with pandas; SAF also needs pyarrow, and HARMOGEN-R beautifulsoup4 and lxml.
"""

import argparse
import csv
import difflib
import html
import re
import xml.etree.ElementTree as ET
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
COLUMNS = ["id", "question_id", "domain", "question", "rubric", "reference", "answer", "max_mark", "human_mark"]


def mohler(path):
    """Mohler et al. (2011): 2,273 short answers to 81 questions; the reference answer; the mean of two graders, 0 to 5."""
    df = pd.read_csv(path, dtype={"id": str})                # the question number is text: 1.10 is not 1.1
    index = df.groupby("id").cumcount()
    return [dict(id=f"mohler:{q}:{i}", question_id=q, domain="short_answer", question=str(a).strip(), rubric="",
                 reference=str(b).strip(), answer=str(c).strip(), max_mark=5.0, human_mark=float(d))
            for q, i, a, b, c, d in zip(df.id, index, df.question, df.desired_answer, df.student_answer, df.score_avg)]


def semeval(path):
    """SemEval-2013 Task 7 (Dzikovska et al., 2013), SciEntsBank and Beetle: the reference answers of the question, joined; the
    human label, correct (1) or any other (0). The reliability subset is left out."""
    def text(el):                                            # Beetle keeps some texts in a raw_text attribute, with tokens below
        if el is None:
            return ""
        raw = el.get("raw_text")
        if raw and raw.strip():
            return raw.strip()
        if (el.text or "").strip():
            return el.text.strip()
        return " ".join(t.text or "" for t in el.findall(".//token")).strip() or "".join(el.itertext()).strip()

    splits = {"train": "seen", "test-unseen-answers": "unseen_ans", "test-unseen-questions": "unseen_q", "test-unseen-domains": "unseen_domain"}
    rows, seen = [], set()
    for subset in ("beetle", "sciEntsBank"):
        for folder, split in splits.items():
            for file in sorted((Path(path) / subset / folder).rglob("*.xml")):
                root = ET.parse(file).getroot()
                reference = " | ".join(r for r in (text(x) for x in root.findall(".//referenceAnswer")) if r)
                for sa in root.findall(".//studentAnswer"):
                    key = f"semeval:{subset}:{split}:{sa.get('id', '')}"
                    if not text(sa) or key in seen:          # the same answer is repeated in the Core, Dependency and Extra folders
                        continue
                    seen.add(key)
                    correct = (sa.get("accuracy", "") or "").strip() == "correct"
                    rows.append(dict(id=key, question_id=f"{subset.lower()}:{root.get('id', file.stem)}", domain="short_answer",
                                     question=text(root.find("questionText")), rubric="", reference=reference, answer=text(sa),
                                     max_mark=1.0, human_mark=float(correct)))
    return rows


def riayn(path):
    """Rubric Is All You Need (Pathak et al., 2025), the data-structures part: 25 problems, six submissions each; the
    question-specific rubric as released; the two graders' joint total."""
    slug = lambda s: re.sub(r"[^a-z0-9]+", "_", str(s).strip().lower()).strip("_")
    problems = pd.read_csv(Path(path) / "rubric_eval_grader1" / "extracted_data.csv")
    scores = pd.read_csv(Path(path) / "combined_human_scores.csv")
    by_name = {slug(r["name"]): r for _, r in problems.iterrows()}
    column = {"Compilation_Error": "compilation_error", "Correct_1": "correct_1", "Correct_2": "correct_2", "Correct_3": "correct_3",
              "TLE": "TLE", "Wrong": "wrong"}

    def find(name):                                          # the scores file shortens or misspells some problem names
        k = slug(name)
        if k in by_name:
            return by_name[k]
        prefix = [g for g in by_name if g.startswith(k) or k.startswith(g)]
        if len(prefix) == 1:
            return by_name[prefix[0]]
        close = difflib.get_close_matches(k, list(by_name), n=1, cutoff=0.8)
        return by_name[close[0]] if close else None

    rows = []
    for _, r in scores.iterrows():
        problem, col = find(r["Problem"]), column.get(r["Submission"])
        total = re.match(r"\s*(-?\d+(?:\.\d+)?)\s*/\s*(\d+(?:\.\d+)?)\s*", str(r["Total Marks"]))
        code = str(problem.get(col, "")).strip() if problem is not None and col else ""
        if not total or float(total.group(2)) <= 0 or not code:
            continue                                         # one submission has no human score
        rows.append(dict(id=f"riayn:dsa:{slug(r['Problem'])}:{slug(r['Submission'])}", question_id=f"dsa:{slug(r['Problem'])}", domain="code",
                         question=str(problem["question"]).strip(), rubric=str(problem["rubric"]).strip(), reference="", answer=code,
                         max_mark=float(total.group(2)), human_mark=float(total.group(1))))
    return rows


def saf(path):
    """SAF, communication networks, English (Filighera et al., 2022): the four published splits together; the reference answer;
    the annotators' joint score. A question's maximum is the score of its answers labelled Correct."""
    d = pd.concat([pd.read_parquet(Path(path) / f"{s}.parquet") for s in ("train", "validation", "test_unseen_answers", "test_unseen_questions")],
                  ignore_index=True)
    number = {q: f"saf:q{i:02d}" for i, q in enumerate(sorted(d.question.unique()))}
    correct = d[d.verification_feedback == "Correct"].groupby("question").score.max()
    top = d.groupby("question").score.max().combine(correct, lambda a, c: c if pd.notna(c) else a)
    return [dict(id=f"saf:{r.id}", question_id=number[r.question], domain="short_answer", question=str(r.question).strip(), rubric="",
                 reference=str(r.reference_answer).strip(), answer=str(r.provided_answer).strip(), max_mark=float(top[r.question]),
                 human_mark=float(r.score)) for r in d.itertuples()]


def harmogenr(path):
    """HARMOGEN-R 2.0 (Mendonca et al., 2026): the non-empty code answers; the instructors' own rubric, one item per line with its
    points; the mean of the four instructors."""
    from bs4 import BeautifulSoup

    def plain(s):                                            # the questions are rich text: code blocks and list items keep their lines
        soup = BeautifulSoup(str(s), "lxml")
        for li in soup.find_all("li"):
            li.insert_before("\n- ")
        for pre in soup.find_all("pre"):
            pre.insert_before("\n")
            pre.insert_after("\n")
        for p in soup.find_all(["p", "br"]):
            p.insert_after("\n")
        return re.sub(r"\n{3,}", "\n\n", html.unescape(soup.get_text())).strip()

    clean = lambda s: str(s).strip()
    read = lambda name, **kw: pd.read_csv(Path(path) / name, encoding="utf-8-sig", **kw)
    q = read("questions.csv")
    q = q[q.type == "code"].set_index("id")
    r = read("student_responses.csv")
    r = r[r.question_id.isin(q.index) & r.response.notna() & (r.response.astype(str).str.strip() != "")]
    crit = read("question_criterias.csv")                    # source 1 is the instructors' rubric
    crit = crit[(crit.source == 1) & crit.question_id.isin(q.index)].sort_values("id")
    rubric = {k: "\n".join(f"- [{float(c.score)} mark(s)] {clean(c.title)}. {clean(c.description)} Pontuação: {clean(c.score_criteria)}"
                           for c in g.itertuples()) for k, g in crit.groupby("question_id")}
    ev = read("evaluations.csv", usecols=["student_response_id", "evaluator_type", "evaluator_id", "score", "source_question_criteria"])
    ev = ev[(ev.evaluator_type == "teacher") & (ev.source_question_criteria == 1)]
    four = ev.groupby("student_response_id").score.agg(list)
    return [dict(id=f"harmogenr:{x.id}", question_id=f"harmogenr:q{x.question_id}", domain="code", question=plain(q.loc[x.question_id, "question"]),
                 rubric=rubric[x.question_id], reference="", answer=str(x.response).strip(), max_mark=float(q.loc[x.question_id, "score"]),
                 human_mark=float(sum(four[x.id]) / len(four[x.id]))) for x in r.itertuples()]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("dataset", choices=["mohler", "semeval", "riayn", "saf", "harmogenr"]), p.add_argument("path")
    p.add_argument("--all", action="store_true", help="keep every answer of the dataset, not only those graded in the study")
    a = p.parse_args()
    rows = globals()[a.dataset](a.path)
    if not a.all:
        graded = set(pd.read_csv(HERE / "grades.csv.gz", usecols=["dataset", "item_id"]).query("dataset == @a.dataset").item_id)
        rows = [r for r in rows if r["id"] in graded]
    with open(f"answers_{a.dataset}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, COLUMNS)
        w.writeheader()
        w.writerows(rows)
    print(f"answers_{a.dataset}.csv: {len(rows)} answers, {len({r['question_id'] for r in rows})} questions")


if __name__ == "__main__":
    main()
