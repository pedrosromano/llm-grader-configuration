"""Recompute the results of "What Should an LLM Grader Be Given?" from the grades in grades.csv.gz, and analyse new grades.

grades.csv.gz holds the grades behind the results on the public datasets of the study (Mohler, SemEval, RIAYN) and on the two
validation datasets (SAF, HARMOGEN-R), one row per answer, configuration and repetition, with the human grade, the tokens and the
cost of the call. Grades are on a 0-1 scale. The text of the questions and answers is in the original datasets.

    python recompute.py                     every table (about a minute)
    python recompute.py --metric mae        the same comparisons in mean absolute error
    python recompute.py --levels 7          agreement on five or seven levels; --halves-up rounds halves up

For grades obtained with grade.py (README.md gives examples):

    python recompute.py --compare a.csv b.csv --answers answers.csv
    python recompute.py --conversation clean.csv shared.csv reversed.csv --answers answers.csv

Agreement is the quadratic weighted kappa (QWK) on six ordered levels (0 to 5) of the mean of an answer's repeated grades; a mean
exactly halfway between two levels goes to the even one. A comparison is made on the answers both configurations graded. Its 95%
interval comes from 10,000 bootstrap resamples of the answers (seed 20260610); a second interval resamples whole questions (not
when there are three questions or fewer, as in HARMOGEN-R, and not for the mean absolute error). p is the two-sided bootstrap
p-value: twice the share of resamples on the far side of zero. The 90% interval gives the tests against the margin of 0.05 QWK:
two configurations are equivalent when it lies inside the margin, and one is non-inferior to the other when the interval excludes
a loss of the margin or more. The paper corrects p-values with Holm's method (holm, below) across families of comparisons that
include PT-CS, so the corrected values cannot be recomputed from this file. Each table also gives the mean absolute error (MAE),
the consistency (SD: the mean standard deviation of an answer's repeated grades, the model's own grades only), the share of
grades that are exactly zero, and the cost of 1000 grades in euros at the providers' standard rates.

Python 3.10 or later, with numpy and pandas.
"""

import argparse
import itertools
from pathlib import Path

import numpy as np
import pandas as pd

RESAMPLES, SEED, MARGIN = 10_000, 20260610, 0.05
LEVELS, HALVES_UP, METRIC = 6, False, "qwk"
GUIDED = "rubric_or_reference"
CLAUDE, GLM = "Claude Sonnet 4.6", "GLM-5.1"
OPENROUTER_GLM = (1.40, 4.40)          # US dollars per million input and output tokens; 0.92 euros per dollar
HERE = Path(__file__).resolve().parent
pd.set_option("display.width", 340, "display.max_rows", 1000, "display.max_columns", 40)


# --------------------------------------------------------------------------------------------------------------- measures
def levels(x):
    """Ordered levels of a 0-1 score. x*(levels-1) is first rounded to 9 decimals, so that a mean exactly halfway between two
    levels is treated as such whatever floating-point error its sum left; halves then go to the even level."""
    y = np.round(np.asarray(x, dtype=float) * (LEVELS - 1), 9)
    return np.clip(np.floor(y + 0.5) if HALVES_UP else np.round(y), 0, LEVELS - 1).astype(int)


def kappas(counts):
    """QWK of each confusion matrix in a stack of shape (B, levels, levels): human grade in rows, model grade in columns."""
    w = np.subtract.outer(np.arange(LEVELS), np.arange(LEVELS)) ** 2.0
    n = counts.sum(axis=(1, 2))
    expected = counts.sum(axis=2)[:, :, None] * counts.sum(axis=1)[:, None, :] / n[:, None, None]
    return 1 - (counts * w).sum(axis=(1, 2)) / (expected * w).sum(axis=(1, 2))


def per_answer(rows):
    """Mean model grade, human grade and question of each answer. An output without a grade enters no mean, and neither does
    an answer without a human grade."""
    graded = rows[rows.model_grade.notna() & rows.human_grade.notna()]
    return graded.groupby("item_id").agg(model=("model_grade", "mean"), human=("human_grade", "first"), question=("question_id", "first"))


def qwk(rows, by_run=False):
    """QWK of the mean of each answer's grades against the human grade; by_run scores every grade on its own."""
    a, graded = per_answer(rows), rows[rows.model_grade.notna() & rows.human_grade.notna()]
    human, model = (graded.human_grade, graded.model_grade) if by_run else (a.human, a.model)
    cells = levels(human) * LEVELS + levels(model)
    return float(kappas(np.bincount(cells, minlength=LEVELS ** 2).reshape(1, LEVELS, LEVELS).astype(float))[0])


def mae(rows):
    a = per_answer(rows)
    return float((a.model - a.human).abs().mean())


def sd(rows):
    """Consistency: the mean standard deviation of an answer's repeated grades, without the grades taken from reasoning off."""
    return float(rows[~rows.fallback].groupby("item_id").model_grade.std().mean())


def zeros(rows):
    """Share of the outputs whose grade is exactly zero."""
    return 100 * float((rows.model_grade < 1e-9).mean())


def eur(rows, price=None):
    """Cost of 1000 grades in euros; with price (dollars per million input and output tokens), priced again from the tokens."""
    if price is None:
        return 1000 * float(rows.cost_eur.mean())
    return 1000 * float((rows.input_tokens * price[0] + rows.output_tokens * price[1]).mean()) / 1e6 * 0.92


def holm(ps):
    """Holm-adjusted p-values, in the order given."""
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    adjusted, running = [0.0] * len(ps), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(ps) - rank) * ps[i]))
        adjusted[i] = running
    return adjusted


def auroc(y, p):
    """Area under the ROC curve of scores p for two labels y (ties share their rank)."""
    r, y = pd.Series(p).rank().to_numpy(), np.asarray(y)
    n1 = int(y.sum())
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * (len(y) - n1)))


# ------------------------------------------------------------------------------------------------------------- comparison
def compare(base, other):
    """other minus base on the answers both graded: N, the two values, the change, and the bootstrap distributions of the change
    over answers and over questions (None when the questions are too few)."""
    a, b = per_answer(base), per_answer(other)
    items = sorted(set(a.index) & set(b.index))
    a, b = a.loc[items], b.loc[items]
    n, size = len(items), LEVELS ** 2
    if METRIC == "mae":
        ea, eb = (a.model - a.human).abs().to_numpy(), (b.model - a.human).abs().to_numpy()
        idx = np.random.default_rng(SEED).integers(0, n, (RESAMPLES, n))
        return dict(n=n, before=ea.mean(), after=eb.mean(), change=eb.mean() - ea.mean(), dist=(eb - ea)[idx].mean(axis=1), dist_q=None)
    ca = levels(a.human) * LEVELS + levels(a.model)
    cb = levels(a.human) * LEVELS + levels(b.model)

    def two(idx):                                            # QWK of base and other for each row of resampled answers
        m = idx.shape[0]
        off = (np.arange(m) * size)[:, None]
        count = lambda c: np.bincount((off + c[idx]).ravel(), minlength=m * size).reshape(m, LEVELS, LEVELS).astype(float)
        return kappas(count(ca)), kappas(count(cb))

    qa, qb = two(np.arange(n)[None, :])
    rng, dist = np.random.default_rng(SEED), []
    for start in range(0, RESAMPLES, 500):
        ra, rb = two(rng.integers(0, n, (min(500, RESAMPLES - start), n)))
        dist.append(rb - ra)
    codes, questions = pd.factorize(a.question)              # counts per question, then whole questions drawn at random
    k, dist_q = len(questions), None
    if k > 3:
        per_q = lambda c: np.bincount(codes * size + c, minlength=k * size).reshape(k, size).astype(float)
        pa, pb, rng, dist_q = per_q(ca), per_q(cb), np.random.default_rng(SEED), np.empty(RESAMPLES)
        for r in range(RESAMPLES):
            pick = rng.integers(0, k, k)
            x, y = kappas(np.stack([pa[pick].sum(0), pb[pick].sum(0)]).reshape(2, LEVELS, LEVELS))
            dist_q[r] = y - x
    return dict(n=n, before=float(qa[0]), after=float(qb[0]), change=float(qb[0] - qa[0]), dist=np.concatenate(dist), dist_q=dist_q)


def single_runs(base, other):
    """The change in QWK when every run is scored on its own (run r of one against run r of the other), averaged over the runs."""
    items, runs = set(base.item_id) & set(other.item_id), sorted(set(base.run) & set(other.run))
    one = lambda d, r: qwk(d[(d.run == r) & d.item_id.isin(items)], by_run=True)
    return float(np.mean([one(other, r) - one(base, r) for r in runs]))


COLUMNS = ["N", "before", "after", "change", "95% CI, answers", "95% CI, questions", "90% CI", "margin 0.05", "p", "single runs",
           "MAE", "SD", "zeros %", "EUR per 1000"]


def row(base, other, price=None):
    """One line of a table: the comparison and, for each side (before / after), error, consistency, zero grades and cost."""
    c = compare(base, other)
    single = f"{single_runs(base, other):+.3f}" if METRIC == "qwk" else ""
    base, other = paired(base, other)
    ci = lambda d, q: "" if d is None else "[{:+.3f}, {:+.3f}]".format(*np.percentile(d, q))
    p = min(1.0, max(2 * min((c["dist"] <= 0).mean(), (c["dist"] >= 0).mean()), 1 / RESAMPLES))
    lo, hi = np.percentile(c["dist"], [5, 95])               # the tests against the margin, on the 90% interval (QWK only)
    margin = "" if METRIC != "qwk" else "equivalent" if -MARGIN < lo and hi < MARGIN else \
        "before non-inferior" if hi < MARGIN else "after non-inferior" if lo > -MARGIN else ""
    pair = lambda f, spec: f"{f(base):{spec}} / {f(other):{spec}}"
    return [c["n"], f"{c['before']:.3f}", f"{c['after']:.3f}", f"{c['change']:+.3f}", ci(c["dist"], [2.5, 97.5]),
            ci(c["dist_q"], [2.5, 97.5]), ci(c["dist"], [5, 95]), margin, f"{p:.4f}",
            single, pair(mae, ".3f"), pair(sd, ".3f"), pair(zeros, ".1f"),
            pair(lambda d: eur(d, price), ".3g")]


def table(title, lines, columns):
    """Print a table and return it."""
    t = pd.DataFrame(lines, columns=columns)
    if METRIC == "mae" and "before" in columns:
        title += " [before, after and change in mean absolute error]"
    print(f"\n{title}\n{t.to_string(index=False)}")
    return t


def show(title, lines, first=("model", "dataset"), extra=()):
    return table(title, lines, list(first) + COLUMNS + list(extra))


def cell(d, **conditions):
    for column, value in conditions.items():
        d = d[d[column] == value]
    return d


def paired(a, b):
    """Both configurations on the answers both graded."""
    items = set(per_answer(a).index) & set(per_answer(b).index)
    return a[a.item_id.isin(items)], b[b.item_id.isin(items)]


# ------------------------------------------------------------------------------------------------------------------ tables
def reasoning(study, base):
    lines, limit = [], []
    for (model, ds), d in study.groupby(["model", "dataset"]):
        on = cell(d, reasoning="on", **base)
        if on.empty:
            continue
        off = cell(d, reasoning="off", **base)
        off = off[off.item_id.isin(set(on.item_id))]
        own = lambda x: x[~x.fallback].groupby("item_id").model_grade.std().dropna()     # the change in SD, with its interval
        s_off, s_on = own(off), own(on)
        both = sorted(set(s_off.index) & set(s_on.index))
        diff = (s_on.loc[both] - s_off.loc[both]).to_numpy()
        rng = np.random.default_rng(SEED)
        means = np.concatenate([diff[rng.integers(0, len(both), (500, len(both)))].mean(axis=1) for _ in range(RESAMPLES // 500)])
        lines.append([model, ds] + row(off, on) + [f"{on.output_tokens.mean() / off.output_tokens.mean():.0f}",
                                                    "[{:+.3f}, {:+.3f}]".format(*np.percentile(means, [2.5, 97.5]))])
        if on.fallback.any():                                # runs that reached the output limit without a grade
            c, k = compare(off, on), compare(off, on[~on.fallback])
            ci = lambda x: "{:+.3f} [{:+.3f}, {:+.3f}]".format(x["change"], *np.percentile(x["dist"], [2.5, 97.5]))
            limit.append([model, ds, len(on), int(on.fallback.sum()), f"{100 * (1 - on.fallback.mean()):.1f}", on.item_id.nunique(),
                          on[on.fallback].item_id.nunique(), f"{100 * on.output_tokens[on.fallback].sum() / on.output_tokens.sum():.0f}",
                          ci(c), ci(k)])
    t = show("Reasoning (RQ1): off (before) and on (after), with guidance, strict prompt, on the sampled answers", lines,
             extra=["output tokens, on / off", "change in SD, 95% CI"])
    return t, table("Reasoning runs that reached the output limit: they take the grade the model gave the answer with reasoning off", limit,
                    ["model", "dataset", "runs", "without a grade", "with a grade %", "answers", "answers affected",
                     "their share of the output tokens %", "change, as in the paper", "change, without those runs"])


def recommended_sampling(g, study, base):
    """Qwen3.5 on the sampled Mohler answers once more, reasoning on, with the sampling that its model card recommends for thinking
    mode (temperature 1.0, top-p 0.95, top-k 20, presence penalty 1.5), next to the study's runs at temperature 0."""
    again = cell(g, experiment="sampling_check")
    d = cell(study, model=again.model.iloc[0], dataset="mohler", **base)
    off = cell(d, reasoning="off")
    off = off[off.item_id.isin(set(again.item_id))]
    lines = [[name, len(on), int(on.fallback.sum())] + row(off, on) + [f"{on.output_tokens.mean():.0f}"]
             for name, on in (("temperature 0 (the study)", cell(d, reasoning="on")), ("recommended sampling", again))]
    return table("Qwen3.5 on Mohler, reasoning off (before) and on (after): the study's sampling and the one its model card recommends",
                 lines, ["sampling, reasoning on", "runs", "without a grade"] + COLUMNS + ["output tokens per run, on"])


def guidance(study, base):
    lines = []
    for (model, ds), d in study.groupby(["model", "dataset"]):
        none = cell(d, reasoning="off", guidance="none")
        if not none.empty:
            lines.append([model, ds] + row(none, cell(d, reasoning="off", **base)))
    return show("Evaluation guidance (RQ2): none (before) and the rubric or reference answer (after), reasoning off", lines)


def semeval(study, base):
    """SemEval's human labels are correct or incorrect: accuracy of the mean grade cut at 0.5, and the area under the ROC curve.
    The interval of the accuracy comes from 10,000 resamples of the answers and that of the area from 2,000."""
    lines = []
    for model, d in study[study.dataset == "semeval"].groupby("model"):
        off = cell(d, reasoning="off", **base)
        for name, a, b in (("guidance", cell(d, reasoning="off", guidance="none"), off), ("reasoning", off, cell(d, reasoning="on", **base))):
            if a.empty or b.empty:
                continue
            a, b = (per_answer(x) for x in paired(a, b))
            b = b.loc[a.index]
            y, pa, pb = a.human.round().astype(int).to_numpy(), a.model.to_numpy(), b.model.to_numpy()
            acc = lambda p, i: float(((p[i] >= 0.5) == y[i]).mean())
            every, rng, d_acc, d_auc = np.arange(len(y)), np.random.default_rng(SEED), [], []
            for _ in range(RESAMPLES):
                i = rng.integers(0, len(y), len(y))
                d_acc.append(acc(pb, i) - acc(pa, i))
            for _ in range(2000):
                i = rng.integers(0, len(y), len(y))
                d_auc.append(auroc(y[i], pb[i]) - auroc(y[i], pa[i]))
            lines.append([model, name, len(y), f"{100 * acc(pa, every):.1f} / {100 * acc(pb, every):.1f}",
                          "[{:+.1f}, {:+.1f}]".format(*(100 * np.percentile(d_acc, [2.5, 97.5]))),
                          f"{auroc(y, pa):.3f} / {auroc(y, pb):.3f}", "[{:+.3f}, {:+.3f}]".format(*np.percentile(d_auc, [2.5, 97.5]))])
    return table("SemEval with its own two labels: before / after each change, on the answers graded both ways", lines,
                 ["model", "change", "N", "accuracy %", "change, 95% CI", "AUROC", "change, 95% CI "])


def decomposition(study, base):
    lines = []
    for (model, ds), d in study.groupby(["model", "dataset"]):
        crit = cell(d, reasoning="off", **dict(base, decomposition="criterion"))
        if not crit.empty:
            lines.append([model, ds] + row(cell(d, reasoning="off", **base), crit))
    return show("Decomposition (RQ3): one holistic score (before) and a score per criterion (after), reasoning off", lines)


def models(study, base):
    """Each model with reasoning off and on, on the answers that all eight configurations graded; the cost counts every call."""
    lines = []
    for ds, d in study.groupby("dataset"):
        cells = {k: x for k, x in cell(d, **base).groupby(["model", "reasoning"])}
        common = set.intersection(*[set(per_answer(x).index) for x in cells.values()])
        for (model, mode), x in cells.items():
            y = x[x.item_id.isin(common)]
            lines.append([ds, model, mode, len(common), f"{qwk(y):.3f}", f"{mae(y):.3f}", f"{sd(y):.3f}", f"{eur(x):.3g}"])
    return table("Models and cost (RQ4): with guidance, strict prompt, on the answers every configuration graded", lines,
                 ["dataset", "model", "reasoning", "N", "QWK", "MAE", "SD", "EUR per 1000"])


def prompts_first_part(g, study, base):
    """Strict against partial credit, and partial credit with a justification first. The strict prompt is the one graded again
    with the partial-credit prompt when there is one, else that of the main comparisons."""
    f1, lines = g[g.experiment == "follow_up_partial_credit"], []
    for (model, ds), d in f1.groupby(["model", "dataset"]):
        strict = cell(d, prompt="strict")
        if strict.empty:
            strict = cell(study, model=model, dataset=ds, reasoning="off", **base)
        partial, justified = cell(d, prompt="partial_credit"), cell(d, prompt="partial_credit_justified")
        human = 100 * float((partial.groupby("item_id").human_grade.first() < 1e-9).mean())
        lines.append([model, ds, "strict -> partial credit"] + row(strict, partial) + [f"{human:.1f}"])
        if not justified.empty:
            lines.append([model, ds, "strict -> justification first"] + row(strict, justified) + [f"{human:.1f}"])
            lines.append([model, ds, "partial credit -> justification first"] + row(partial, justified) + [f"{human:.1f}"])
    return show("The prompt (follow-up, first part): before -> after, reasoning off", lines, first=("model", "dataset", "prompts"),
                extra=["human zeros %"])


def prompt_engineering(g):
    """Each candidate prompt, and the code prompt, against the partial-credit prompt on RIAYN; for the two models that
    developed the prompts, against the partial-credit prompt graded in the same batch."""
    f1, f2, lines = g[g.experiment == "follow_up_partial_credit"], g[g.experiment == "follow_up_prompt_engineering"], []
    for model, d in f2.groupby("model"):
        control = cell(d, prompt="partial_credit")
        if control.empty:
            control = cell(f1, model=model, dataset="riayn", prompt="partial_credit")
        for name, x in d[d.prompt != "partial_credit"].groupby("prompt"):
            undeserved = lambda r: 100 * float(((r.model_grade < 1e-9) & (r.human_grade >= 0.2)).mean())
            lines.append([model, name] + row(control, x) + [f"{undeserved(control):.1f} / {undeserved(x):.1f}"])
    return show("Prompt engineering on RIAYN (follow-up, second part): partial credit (before) and each candidate or the code prompt (after)",
                lines, first=("model", "prompt"), extra=["undeserved zeros %"])


def bottom_of_scale(g, configurations):
    """Errors in both directions at the bottom of the scale, per prompt, on code, reasoning off."""
    code = pd.concat([cell(configurations, dataset="riayn"), cell(g, experiment="validation", dataset="harmogenr")])
    code = cell(code, reasoning="off", guidance=GUIDED, decomposition="holistic")
    code, lines = code[code.model_grade.notna()], []
    for (ds, model, prompt), d in code[code.prompt.isin(["strict", "partial_credit", "code_prompt"])].groupby(["dataset", "model", "prompt"]):
        credited, zero = d[d.human_grade >= 0.2], d[d.human_grade < 1e-9]
        lines.append([ds, model, prompt, credited.item_id.nunique(), f"{100 * (credited.model_grade < 1e-9).mean():.1f}",
                      zero.item_id.nunique(), f"{100 * (zero.model_grade > 1e-9).mean():.1f}", f"{zero.model_grade.mean():.3f}"])
    return table("Errors at the bottom of the scale, on code: zeros to answers the human graders gave at least 20% of the marks, and marks"
                 " to answers they scored zero", lines,
                 ["dataset", "model", "prompt", "credited answers", "zeros to them %", "zero answers", "marks to them %", "mean grade"])


def describe(r):
    """What a configuration changes from the guide."""
    parts = [f"reasoning {r.reasoning}"] if r.reasoning == "on" else []
    parts.append("no guidance" if r.guidance == "none" else f"{r.prompt} prompt")
    if r.decomposition == "criterion":
        parts.append("criterion scoring")
    return ", ".join(parts) + (f" ({r.provider})" if r.model == GLM else "")


def guide_on_study_data(configurations):
    """The guide against every other configuration of the same model, and every configuration without reasoning, of any model,
    on the answers they all graded."""
    key, lines, field = ["provider", "reasoning", "guidance", "prompt", "decomposition"], [], []
    for ds, d in configurations.groupby("dataset"):
        guide = dict(reasoning="off", guidance=GUIDED, decomposition="holistic", prompt="code_prompt" if ds == "riayn" else "partial_credit")
        for model, m in d.groupby("model"):
            gd = cell(m, **guide)
            if gd.empty:
                continue
            for _, alt in m.groupby(key):
                if not all(alt[c].iloc[0] == v for c, v in guide.items()):
                    # both sides of a GLM-5.1 comparison are priced at the rates of the guide's provider
                    lines.append([model, ds, describe(alt.iloc[0])] + row(gd, alt, OPENROUTER_GLM if model == GLM else None))
        off = {k: x for k, x in cell(d, reasoning="off").groupby(["model"] + key)}
        common = set.intersection(*[set(x.item_id) for x in off.values()])
        for k, x in off.items():
            y = x[x.item_id.isin(common)]
            is_guide = all(x[c].iloc[0] == v for c, v in guide.items())
            field.append([ds, k[0], "the guide" if is_guide else describe(x.iloc[0]), len(common), f"{qwk(y):.3f}", f"{eur(y):.3g}"])
    t = show("The guide (before) against every other configuration of the same model (after), on the study's public datasets. For GLM-5.1"
             " both sides are priced at the rates of the guide's provider, OpenRouter", lines, first=("model", "dataset", "configuration"))
    return t, table("Every configuration without reasoning, of any model, on the answers they all graded", field,
                    ["dataset", "model", "configuration", "N", "QWK", "EUR per 1000"])


def validation(g):
    """The guide against each alternative on SAF and HARMOGEN-R. The guide asks for partial credit; on code (HARMOGEN-R) with the
    code prompt, against which the partial-credit prompt is one more alternative. Reasoning on was graded with the partial-credit
    prompt."""
    v, lines, by_question, same = g[g.experiment == "validation"], [], [], []
    for (ds, model), d in v.groupby(["dataset", "model"]):
        guide = dict(reasoning="off", guidance=GUIDED, prompt="code_prompt" if ds == "harmogenr" else "partial_credit", decomposition="holistic")
        alternatives = {"no guidance": dict(reasoning="off", guidance="none"), "strict prompt": dict(guide, prompt="strict"),
                        "partial-credit prompt": dict(guide, prompt="partial_credit"),
                        "criterion scoring": dict(guide, decomposition="criterion"),
                        "reasoning on": dict(guide, reasoning="on", prompt="partial_credit")}
        if ds != "harmogenr":
            del alternatives["partial-credit prompt"]
        gd = cell(d, **guide)
        for name, conditions in alternatives.items():
            alt = cell(d, **conditions)
            if alt.empty:
                continue
            lines.append([model, ds, name] + row(gd, alt))
            if ds == "harmogenr" and name != "no guidance":  # its three questions, each on its own
                for i, (_, q) in enumerate(alt.groupby("question_id"), 1):
                    by_question.append([model, f"question {i}", name] + row(gd[gd.item_id.isin(set(q.item_id))], q))
        on = cell(d, reasoning="on", guidance=GUIDED, prompt="partial_credit", decomposition="holistic")
        if not on.empty:
            same.append([model, ds] + row(cell(d, reasoning="off", guidance=GUIDED, prompt="partial_credit", decomposition="holistic"), on))
    first = ("model", "dataset", "alternative")
    return (show("Validation: the guide (before) against each alternative (after), on SAF and HARMOGEN-R", lines, first=first),
            show("Validation, HARMOGEN-R question by question: the guide (before) against each alternative (after)", by_question,
                 first=("model", "question", "alternative")),
            show("Validation: reasoning off (before) and on (after) with the same partial-credit prompt", same))


def instructors(g):
    """HARMOGEN-R, under the guide: each model and each instructor against the same reference, the mean of the other three
    instructors, and the model minus the instructor with a 95% interval over the answers."""
    scores = pd.read_csv(HERE / "harmogenr_instructors.csv").set_index("item_id")
    guide = cell(g, experiment="validation", dataset="harmogenr", reasoning="off", prompt="code_prompt", decomposition="holistic")
    kappa = lambda a, b: float(kappas(np.bincount(b * LEVELS + a, minlength=LEVELS ** 2).reshape(1, LEVELS, LEVELS).astype(float))[0])
    pairs = [(levels(scores[c]), levels(scores.drop(columns=c).mean(axis=1))) for c in scores.columns]
    ci = lambda point, dist: "{:+.3f} [{:+.3f}, {:+.3f}]".format(point, *np.percentile(dist, [2.5, 97.5]))
    lines = [["each instructor, QWK"] + [f"{kappa(a, r):.3f}" for a, r in pairs] + [""]]
    for model, d in guide.groupby("model"):
        p = levels(d.groupby("item_id").model_grade.mean().reindex(scores.index))
        rng, n = np.random.default_rng(SEED), len(p)
        dist = np.array([[kappa(p[i], r[i]) - kappa(a[i], r[i]) for a, r in pairs] for i in (rng.integers(0, n, n) for _ in range(RESAMPLES))])
        point = [kappa(p, r) - kappa(a, r) for a, r in pairs]
        lines.append([f"{model}, QWK"] + [f"{kappa(p, r):.3f}" for _, r in pairs] + [""])
        lines.append([f"{model}, minus the instructor"] + [ci(x, dist[:, j]) for j, x in enumerate(point)] + [ci(np.mean(point), dist.mean(axis=1))])
    return table("HARMOGEN-R, models under the guide and instructors against the same reference. In each column the reference is the mean"
                 " of the other three instructors, and the instructor compared is the one left out", lines,
                 [""] + [f"instructor {i}" for i in range(1, 5)] + ["average"])


# -------------------------------------------------------------------------------------------------------- your own grades
def read_grades(file, answers, group="question_id"):
    """An output of grade.py as rows like those of grades.csv.gz, with the human marks of the answers file (column human_mark)
    and the group that the second interval resamples: the question (column question_id) or the exam (column exam)."""
    a = pd.read_csv(answers, dtype=str).set_index("id")
    d = pd.read_csv(file, dtype={"id": str})
    human = pd.to_numeric(d.id.map(a.human_mark), errors="coerce") if "human_mark" in a else np.nan
    return pd.DataFrame({"item_id": d.id, "question_id": d.id.map(a[group]) if group in a else "", "exam": d.id.map(a.exam) if "exam" in a else "",
                         "run": d.run, "human_grade": human / d.max_mark, "model_grade": d.score / d.max_mark, "fallback": False,
                         "cost_eur": np.nan, "input_tokens": d.get("input_tokens", np.nan), "output_tokens": d.output_tokens})


def own_files(files, answers, group, fallback):
    """One output of grade.py against the human marks, or two compared. With fallback, a run of the second file without a grade
    takes the grade the first file gave the same answer and run: the paper's rule for reasoning runs that return no grade."""
    frames = [read_grades(f, answers, group) for f in files]
    if fallback and len(frames) == 2:
        first, missing = frames[0].set_index(["item_id", "run"]).model_grade, frames[1].model_grade.isna()
        taken = first.reindex(pd.MultiIndex.from_frame(frames[1].loc[missing, ["item_id", "run"]])).to_numpy()
        frames[1].loc[missing, "model_grade"], frames[1].loc[missing, "fallback"] = taken, ~pd.isna(taken)
    tokens = lambda d: f"{d.input_tokens.mean():.0f} + {d.output_tokens.mean():.0f}"
    for f, d in zip(files, frames):
        print(f"{f}: {len(per_answer(d))} answers with a human mark, QWK {qwk(d):.3f}, MAE {mae(d):.3f}, SD {sd(d):.3f}, "
              f"zero grades {zeros(d):.1f}%, tokens per call (input + output) {tokens(d)}")
    if len(frames) == 2:
        line = dict(zip(COLUMNS, row(*frames)))
        line.pop("EUR per 1000")
        line = {("95% CI, exams" if k == "95% CI, questions" and group == "exam" else k): v for k, v in line.items()}
        return table(f"{files[0]} (before) against {files[1]} (after)", [list(line.values())], list(line))


def conversation(files, answers):
    """Conversation state, from three outputs of grade.py on the same exams: a clean conversation per answer, a shared conversation
    in the exam's order, and a shared conversation in the reverse order (--reverse). Grades as a fraction of the scale; no human
    mark is used. The intervals resample whole exams (column exam of the answers file)."""
    clean, shared, reverse = (read_grades(f, answers).dropna(subset=["model_grade"]) for f in files)
    exam = pd.concat([clean, shared, reverse]).drop_duplicates("item_id").set_index("item_id").exam

    def effect(name, v):                                     # v: one value per answer, or per answer and run
        of = exam.loc[[i[0] if isinstance(i, tuple) else i for i in v.index]].to_numpy()
        groups = [np.flatnonzero(of == e) for e in pd.unique(of)]
        values = v.to_numpy(dtype=float)
        sums, counts = np.array([values[k].sum() for k in groups]), np.array([len(k) for k in groups])
        idx = np.random.default_rng(SEED).integers(0, len(groups), (RESAMPLES, len(groups)))
        dist = sums[idx].sum(axis=1) / counts[idx].sum(axis=1)
        p = min(1.0, 2 * min((dist <= 0).mean(), (dist >= 0).mean()))
        return [name, len(groups), f"{values.mean():+.4f}", "[{:+.4f}, {:+.4f}]".format(*np.percentile(dist, [2.5, 97.5])), f"{p:.4f}"]

    both = pd.concat([shared, reverse])
    means = pd.DataFrame({"clean": clean.groupby("item_id").model_grade.mean(), "shared": both.groupby("item_id").model_grade.mean()}).dropna()
    runs = lambda d: d.pivot_table(index="item_id", columns="run", values="model_grade")
    nat, rev = runs(shared), runs(reverse)
    order = pd.DataFrame({"own": shared.groupby(["item_id", "run"]).model_grade.first(), "reverse": reverse.groupby(["item_id", "run"]).model_grade.first()}).dropna()
    t = table("Conversation state: the mean grade in a shared conversation minus that in a clean one, and the change between the exam's"
              " own order and the reverse (95% intervals over exams)",
              [effect("shared minus clean", means.shared - means.clean), effect("order, typical size", (order.own - order.reverse).abs()),
               effect("order, average shift", order.own - order.reverse)], ["effect", "exams", "mean", "95% CI", "p"])
    common, r = nat.index.intersection(rev.index), sorted(set(nat.columns) & set(rev.columns))
    by_order = np.nanmean([(nat.loc[common, k] - rev.loc[common, k]).abs().mean() for k in r])
    noise = np.nanmean([(x[i] - x[j]).abs().mean() for x in (nat, rev) for i, j in itertools.combinations(x.columns, 2)])
    print(f"\nMean change of an answer's grade between the two orders, same repetition: {by_order:.3f}; between two repetitions in the same"
          f" order: {noise:.3f} ({by_order / noise:.1f} times)")
    print(f"Consistency (SD across repetitions): clean {clean.groupby('item_id').model_grade.std().mean():.3f}, "
          f"shared {np.nanmean([x.std(axis=1).mean() for x in (nat, rev)]):.3f}")
    return t, by_order, noise


def main():
    global LEVELS, HALVES_UP, METRIC
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--metric", default="qwk", choices=["qwk", "mae"]), p.add_argument("--levels", type=int, default=6)
    p.add_argument("--halves-up", action="store_true")
    p.add_argument("--compare", nargs="+", metavar="FILE", help="one output of grade.py, or two to compare")
    p.add_argument("--conversation", nargs=3, metavar="FILE", help="outputs of grade.py: clean, shared, shared with --reverse")
    p.add_argument("--answers", help="the answers file given to grade.py, with the human marks in the column human_mark")
    p.add_argument("--resample", default="question_id", choices=["question_id", "exam"],
                   help="with --compare, the group of the second interval: questions, or exams (whole exam against one question per call)")
    p.add_argument("--fallback", action="store_true",
                   help="with --compare, a run of the second file without a grade takes the first file's grade (the paper's rule for reasoning)")
    a = p.parse_args()
    LEVELS, HALVES_UP, METRIC = a.levels, a.halves_up, a.metric
    if (a.compare or a.conversation) and not a.answers:
        p.error("--compare and --conversation need --answers, the answers file given to grade.py")
    if a.compare:
        if len(a.compare) > 2:
            p.error("--compare takes one or two outputs of grade.py")
        return own_files(a.compare, a.answers, a.resample, a.fallback)
    if a.conversation:
        return conversation(a.conversation, a.answers)

    g = pd.read_csv(HERE / "grades.csv.gz", dtype={"question_id": str})
    study = g[g.experiment == "main"]
    base = dict(guidance=GUIDED, prompt="strict", decomposition="holistic")
    # every configuration of the study once: the strict prompt as graded in the main comparisons (Claude Sonnet 4.6 graded it with
    # the follow-up), the other prompts from the follow-up, and the code prompt
    f1, f2 = g[g.experiment == "follow_up_partial_credit"], g[g.experiment == "follow_up_prompt_engineering"]
    configurations = pd.concat([study, f1[(f1.prompt != "strict") | (f1.model == CLAUDE)], f2[f2.prompt == "code_prompt"]])

    reasoning(study, base)
    recommended_sampling(g, study, base)
    guidance(study, base)
    if METRIC == "qwk":
        semeval(study, base)
    decomposition(study, base)
    if METRIC == "qwk":
        models(study, base)
    prompts_first_part(g, study, base)
    prompt_engineering(g)
    if METRIC == "qwk":
        bottom_of_scale(g, configurations)
    guide_on_study_data(configurations)
    validation(g)
    if METRIC == "qwk":
        instructors(g)


if __name__ == "__main__":
    main()
