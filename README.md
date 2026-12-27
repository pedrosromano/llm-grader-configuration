# What Should an LLM Grader Be Given? Harness, parser, prompts, grades, and analysis

Code and data of the paper *What Should an LLM Grader Be Given? Reasoning, Guidance, Scope, and Cost in Grading Code and
Short Answers* (submitted to IEEE Access). With these files a reader can apply the paper's configuration guide to
their own answers, repeat the study's comparisons with other models, and recompute the reported results.

## Contents

| File | What it is |
|---|---|
| `grade.py` | The grading harness. It builds the prompt, calls the model, and reads the grade. By default it applies the configuration guide; its options change one setting at a time, as in the study. |
| `output_parser.py` | The output parser of the study: it reads the grade in a model's raw output. An output without a grade is never read as zero. |
| `prompts.py` | Every prompt of the study, verbatim. |
| `prepare_datasets.py` | Turns each public dataset into an answers file for `grade.py`, with the questions, guidance, answers, and human marks exactly as the study used them. |
| `recompute.py` | The analysis: agreement, intervals over answers and over questions or exams, p-values, the tests against the margin, error, consistency, zero grades, cost, and the conversation state. It recomputes the paper's results on the datasets below and analyses new grades produced by `grade.py`. |
| `grades.csv.gz` | The grades behind the paper's results on the public datasets of the study (Mohler, SemEval-2013 Task 7, Rubric Is All You Need) and on the two validation datasets (SAF, HARMOGEN-R): 265,681 graded calls, one row per answer, configuration, and repetition. |
| `harmogenr_instructors.csv` | The grades of the four HARMOGEN-R instructors on the 0 to 1 scale, for the comparison of models and instructors. |
| `example_answers.csv`, `example_exams.csv` | Four invented answers and two invented exams, to try `grade.py`. |

The text of the questions and answers of the five datasets is in the original datasets; `prepare_datasets.py`
reads it from there. PT-CS, the sixth dataset of the paper, consists of students' exam answers and is not
released; no file here holds anything from it.

## How these files relate to the code of the study

`grade.py` and `recompute.py` are one-file versions of the harness and of the analysis code that we ran, written
for this release and checked against that code. `output_parser.py` is the parser that we ran, and `prompts.py`
holds the prompt files that we ran.

- For each of the 355,777 grades stored in the study, `grade.py` builds the same prompt, character by character,
  and reads the same grade from the model's output. This covers one question per call, whole exams, and shared
  conversations. It also builds the same request as the study for each of the six model backends.
- From the public datasets, `prepare_datasets.py` writes the same question, guidance, answer, and human mark that
  the study used for every answer in `grades.csv.gz`.
- Every value that `recompute.py` prints for the five datasets equals the value from the code behind the paper
  and its supplementary material. Its analyses of whole exams and of the conversation state give the paper's
  values on the PT-CS exams.

Left out of this release: the store of the runs, the ledger of the spend, the submission of part of the GPT-5.1
and Claude Sonnet 4.6 calls through the providers' batch endpoints, and the import of PT-CS. None of them changes
a request or the reading of a grade.

## Grading

Python 3.10 or later; `grade.py` needs no other package (tested with Python 3.12 and 3.13).

```
export LLM_API_KEY=...
python grade.py example_answers.csv out.csv --model MODEL --base-url https://.../v1 \
    --reasoning '{"chat_template_kwargs": {"enable_thinking": false}}'
```

The answers file has one row per answer, with the columns `id`, `domain` (`code` or `short_answer`), `question`,
`rubric`, `reference`, `answer`, and `max_mark`. Give the rubric or the reference answer and leave the other
empty. In the study, a rubric with separate items was written one item per line, as `- [2 mark(s)] text of the
item`. The output file has one row per answer and repetition: `id`, `run`, `score`, `max_mark`, `input_tokens`,
`output_tokens`, and `raw` (the model's output). A score outside the scale is brought to its nearest end, and an
output without a score leaves `score` empty. Use one output file for each configuration: a run that is started
again continues the file it finds. A rate limit or a server error is tried again; any other error stops the run
with the provider's message.

With no option, `grade.py` applies the guide: the rubric or the reference answer, the code prompt on code and
the partial-credit prompt on short answers, one question per call, one holistic score, and a new conversation
for each answer. Reasoning is switched off with the provider's own setting, given in `--reasoning`. The grades
are proposals for the teacher to review.

| Option | Setting it changes |
|---|---|
| `--prompt` | `strict`, `partial_credit`, `partial_credit_justified`, `code_prompt`, or `candidate_A` to `candidate_E` (the candidate prompts of the follow-up experiment) |
| `--no-guidance` | leaves out the rubric and the reference answer; the prompt then asks for the score alone |
| `--criterion` | asks for a score per rubric criterion and the total |
| `--scope exam` | grades all the answers of an exam in one call |
| `--conversation shared` | grades the answers of an exam one after another in the same conversation; `--reverse` reverses their order |
| `--reasoning`, `--extra` | the provider's reasoning setting and any other field of the request, as JSON |
| `--temperature`, `--top-p`, `--max-tokens`, `--runs` | sampling, output limit, and repetitions (the study: temperature 0, top-p 1, 4096 tokens and 32768 with reasoning on, 5 repetitions and 3 in the validation) |

Whole exams and shared conversations need the column `exam` in the answers file, and whole exams also the column
`question_id`; the answers of an exam must be of one type. The whole-exam prompt is the one of the study: each
question with its maximum mark, its rubric, and its answer. It gives the rubric with no request for how to apply
it, and it does not show a reference answer.

The study compared reasoning, guidance, scope, decomposition, and conversation state under the strict prompt
(`--prompt strict`), its baseline. The guide differs from that baseline in the prompt.

The settings of the study, per model:

| Model | `--base-url` | `--model` | Other options (reasoning off; on in parentheses) |
|---|---|---|---|
| Qwen3.5-35B-A3B | `https://api.deepinfra.com/v1/openai` | `Qwen/Qwen3.5-35B-A3B` | `--reasoning '{"chat_template_kwargs": {"enable_thinking": false}}'` (`true`) |
| DeepSeek-V4-Flash | `https://api.deepinfra.com/v1/openai` | `deepseek-ai/DeepSeek-V4-Flash` | the same |
| GLM-5.1 | `https://api.deepinfra.com/v1/openai` | `zai-org/GLM-5.1` | the same |
| GLM-5.1 (OpenRouter) | `https://openrouter.ai/api/v1` | `z-ai/glm-5.1` | `--reasoning '{"reasoning": {"enabled": false}}'` (`true`) `--extra '{"provider": {"order": ["z-ai"], "allow_fallbacks": false}}'` |
| GPT-5.1 | `https://api.openai.com/v1` | `gpt-5.1` | `--api openai --reasoning '{"reasoning_effort": "none"}'` (`"high"`) |
| Claude Sonnet 4.6 | `https://api.anthropic.com` | `claude-sonnet-4-6` | `--api anthropic` (graded with reasoning off only) |

`--api chat`, the default, is the OpenAI-compatible chat interface, which most providers offer. `--api openai`
is for OpenAI's reasoning models, which take no temperature. `--api anthropic` is Anthropic's Messages API,
with the JSON object that the prompt asks for set as the output format. The calls of the study were made between
June and November 2026, and those of the check with the recommended sampling (below) in December 2026; providers
change the models they serve, so check the identifiers before a new run.

One check graded the 175 Mohler answers of the reasoning comparison again with Qwen3.5, reasoning on, and the
sampling that its model card recommends for thinking mode, in place of temperature 0:
`--temperature 1.0 --top-p 0.95 --extra '{"top_k": 20, "presence_penalty": 1.5}'`.

## The datasets of the study

`prepare_datasets.py` reads each dataset as its authors publish it and writes `answers_<dataset>.csv`, ready for
`grade.py`. Its `id` column is the `item_id` of `grades.csv.gz`. It needs pandas; SAF also needs pyarrow, and
HARMOGEN-R beautifulsoup4 and lxml.

| Dataset | Published at | Command |
|---|---|---|
| Mohler | `github.com/gsasikiran/Comparative-Evaluation-of-Pretrained-Transfer-Learning-Models-on-ASAG`, the file `comparative_evaluation_on_mohler_dataset/dataset/mohler_dataset_edited.csv` | `python prepare_datasets.py mohler PATH/mohler_dataset_edited.csv` |
| SemEval-2013 Task 7 | `github.com/myrosia/semeval-2013-task7`, the archive `semeval-5way.zip`, unzipped | `python prepare_datasets.py semeval PATH/semeval-5way` |
| Rubric Is All You Need (RIAYN) | `huggingface.co/datasets/BITS-Pilani-GRC/RubricEval`, the folder `dsa_data` | `python prepare_datasets.py riayn PATH/RubricEval/dsa_data` |
| SAF | `huggingface.co/datasets/Short-Answer-Feedback/saf_communication_networks_english`, the four parquet files `train`, `validation`, `test_unseen_answers`, and `test_unseen_questions` in one folder | `python prepare_datasets.py saf PATH` |
| HARMOGEN-R | `doi.org/10.5281/zenodo.19534458` (version 2.0), the tables `questions.csv`, `student_responses.csv`, `question_criterias.csv`, and `evaluations.csv` of its folder `csv/tables` | `python prepare_datasets.py harmogenr PATH/csv/tables` |

We fetched the first three in June 2026 and the last two in October 2026. The files written hold the answers
graded in the study: all 2,273 of Mohler, 149 of RIAYN (one of its 150 has no human score), the 129 non-empty
code answers of HARMOGEN-R, and the 800 SemEval and 300 SAF answers drawn at random for it; `--all` keeps every
answer. Reasoning on was graded on part of them (175 answers of Mohler and of SemEval, 150 of SAF, and all of
RIAYN and HARMOGEN-R): the rows of `grades.csv.gz` with `reasoning` equal to `on` say which. For SemEval, whose
human labels are correct or incorrect, the human mark is 1 or 0.

## Analysis

With numpy and pandas (tested with Python 3.13, numpy 2.4, and pandas 3.0):

```
python recompute.py                  # every table, in about a minute
python recompute.py --metric mae     # the same comparisons in mean absolute error
python recompute.py --levels 7       # agreement on five or seven levels; --halves-up rounds halves up
```

It prints these tables from `grades.csv.gz`:

1. Reasoning off and on (RQ1), with the output tokens that reasoning adds and the change in consistency; the
   reasoning runs that reached the output limit, and the result without them; Qwen3.5 on Mohler with the sampling
   that its model card recommends.
2. Evaluation guidance (RQ2).
3. SemEval with its own two labels: accuracy and area under the ROC curve.
4. Decomposition (RQ3).
5. Models and cost (RQ4), on the answers every configuration graded.
6. The follow-up experiment: the strict, partial-credit, and justification-first prompts; each candidate prompt
   and the code prompt on RIAYN; errors at the bottom of the scale.
7. The guide against every other configuration of the same model, the baseline and reasoning on among them, and
   every configuration without reasoning of every model.
8. The validation on SAF and HARMOGEN-R: the guide against each alternative, HARMOGEN-R question by question,
   reasoning with the same prompt, and models and instructors against the same reference.

Each comparison is made on the answers both configurations graded. It gives the 95% interval over answers, the
95% interval over questions, the 90% interval with its verdict against the margin of 0.05 (equivalent, or which
side is non-inferior), the p-value, the change when every run is scored on its own, and, for each side, the
error, the consistency, the share of zero grades, and the cost. The interval over questions is left empty for
HARMOGEN-R, which has three questions, and for the mean absolute error.

### Repeating a comparison with another model

```
python prepare_datasets.py riayn PATH/RubricEval/dsa_data
python grade.py answers_riayn.csv strict.csv --prompt strict --runs 5 --model MODEL --base-url URL --reasoning '...'
python grade.py answers_riayn.csv guide.csv --runs 5 --model MODEL --base-url URL --reasoning '...'
python recompute.py --compare strict.csv guide.csv --answers answers_riayn.csv
```

`--compare` takes one or two outputs of `grade.py` and the answers file, whose column `human_mark` holds the
human marks. With two files it prints the same comparison as the tables above, with the tokens per call in place
of the cost; with one file, that file's agreement, error, and consistency (the consistency needs two repetitions
or more). The other comparisons of the study follow the same pattern:

- Reasoning: grade once with reasoning off and once with it on, then `--compare off.csv on.csv --fallback`. With
  `--fallback`, a reasoning run without a grade takes the grade that the model gave the same answer and
  repetition with reasoning off, as in the paper.
- Whole exam: grade once with `--prompt strict` and once with `--scope exam`, then
  `--compare one.csv exam.csv --answers exams.csv --resample exam`, which resamples whole exams in the second
  interval.
- Conversation state: grade three times, with `--prompt strict`, with `--prompt strict --conversation shared`,
  and with `--prompt strict --conversation shared --reverse`, then
  `python recompute.py --conversation clean.csv shared.csv reversed.csv --answers exams.csv`. It prints the
  shift of the grades in a shared conversation, the effect of the order against the change between repetitions,
  and the consistency, with intervals over exams. It uses no human mark.

### What cannot be recomputed from these files

- The paper's values on PT-CS, which is not released. The code that produces them is here and runs on any set
  of exams.
- Holm's correction, because each family of comparisons in the paper includes PT-CS. The function is in
  `recompute.py` (`holm`), and the uncorrected p-values are printed.
- The counts of reasons in the models' written justifications, which pool PT-CS and RIAYN; the supplementary
  material lists the expressions counted.
- The agreement between the two Mohler graders, which needs their separate scores, in the original dataset.

## Columns of grades.csv.gz

| Column | Meaning |
|---|---|
| `experiment` | `main` (the comparisons of RQ1 to RQ4), `follow_up_partial_credit` (the first part of the follow-up experiment: the strict, partial-credit, and justification-first prompts), `follow_up_prompt_engineering` (the candidate prompts and the code prompt on RIAYN, with the partial-credit prompt graded in the same batch), `validation` (SAF and HARMOGEN-R), `sampling_check` (Qwen3.5 on the 175 Mohler answers of the reasoning comparison, reasoning on, with the sampling that its model card recommends) |
| `dataset` | `mohler`, `semeval`, `riayn`, `saf`, `harmogenr` |
| `question_id`, `item_id` | identifiers of the question and of the answer, as written by `prepare_datasets.py` |
| `model` | Qwen3.5-35B-A3B, DeepSeek-V4-Flash, GLM-5.1, GPT-5.1, Claude Sonnet 4.6 |
| `provider` | the API that served the call |
| `reasoning` | `off` or `on` |
| `guidance` | `none` or `rubric_or_reference` (the rubric for code, the reference answer for short answers) |
| `prompt` | `strict`, `partial_credit`, `partial_credit_justified`, `code_prompt` (the guide's prompt on code), `candidate_A` to `candidate_E` (the candidate prompts A to E of Fig. 1 of the paper), or `none` (no guidance, so nothing to apply) |
| `decomposition` | `holistic` or `criterion` |
| `run` | repetition index |
| `human_grade` | the human grade, divided by the question's maximum mark (0 to 1); for SemEval, 1 for the label correct and 0 for any other |
| `model_grade` | the model's grade, divided by the question's maximum mark and brought to the 0 to 1 scale; empty when the output had no grade (five calls without reasoning), in which case the call enters no agreement measure and counts for the cost |
| `fallback` | `True` when a reasoning run returned no grade and the grade shown is the one the same model gave that answer with reasoning off and the same prompt |
| `input_tokens`, `output_tokens`, `cost_eur` | tokens of the call and its cost at the provider's standard rates (0.92 euros per US dollar) |

The file holds the runs that enter the paper's results. Runs that enter none are left out: repeated or
unfinished runs, and the runs of alternatives that the paper does not report.

## Method

Agreement is the quadratic weighted kappa on six ordered levels (0 to 5) of the mean of an answer's repeated
grades; a mean exactly halfway between two levels goes to the even one. A difference between two configurations
is computed on the answers both graded, with a 95% bootstrap interval from 10,000 resamples of the answers (seed
20260610) and another that resamples whole questions. The interval of the area under the ROC curve on SemEval
uses 2,000 resamples. The margin for equivalence and non-inferiority is 0.05.

## Licence

The code (`grade.py`, `output_parser.py`, `prompts.py`, `prepare_datasets.py`, `recompute.py`) is under the MIT
licence (see `LICENSE`). The models' grades in `grades.csv.gz` are under CC BY 4.0. The human grades in
`grades.csv.gz` and in `harmogenr_instructors.csv` come from the original datasets and remain under their terms:
SemEval-2013 Task 7 (Dzikovska et al., 2013; CC BY-SA), SAF (Filighera et al., 2022; CC BY 4.0), HARMOGEN-R
(Mendonça et al., 2026; CC BY 4.0), and, for Mohler et al. (2011) and Rubric Is All You Need (Pathak et al.,
2025), the terms on the pages given above.
