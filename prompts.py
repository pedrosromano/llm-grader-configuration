"""The prompt blocks of the study, verbatim. grade.py joins four of them into one message: the task, the guidance (a rubric or a
reference answer, with the request for how to apply it), the question with the answer, and the output format. $ marks what is
filled in for each answer. For a whole exam in one call, the message is the task, every question with its rubric and answer,
and the whole_exam output format.
"""

TASK = {
    "code": """\
You are an experienced computer-science instructor grading a student's CODE submission
for a programming exam. Assess the LOGICAL correctness of the solution against the problem
requirements. Conceptual understanding and algorithmic correctness take precedence over
minor syntax errors. Be objective and consistent.""",
    "short_answer": """\
You are an experienced instructor grading a student's SHORT ANSWER to an exam question.
Assess whether the answer is correct and complete with respect to what the question asks.
Be objective and consistent.""",
}

RUBRIC = {
    "strict": """\
Grade strictly according to the following question-specific rubric. Award and deduct marks
exactly as the rubric specifies; do not invent criteria.
RUBRIC:
$grounding_body""",
    "partial_credit": """\
Use the following question-specific rubric to award marks. Give the marks for every rubric item the
answer satisfies, even when the answer is incomplete or contains errors (for code, even when it would
not compile), and apply any deductions the rubric specifies; do not invent criteria. A partially
correct answer earns partial marks; give 0 only when the answer earns none of the rubric's marks.
RUBRIC:
$grounding_body""",
    "code_prompt": """\
Use the following question-specific rubric to award marks, as a teacher grades a written exam. Treat each rubric
item on its own: give its marks when the answer achieves what the item asks for, even with a different approach,
different names, or code that would not compile, and give part of its marks when the answer achieves part of it.
Mistakes in one part do not cancel the marks earned in another. An answer with the right idea but incomplete or
faulty code still earns a substantial part of the marks. Apply any deductions the rubric specifies and do not
invent criteria. Give 0 only to an answer that is blank, irrelevant, or wrong throughout.
RUBRIC:
$grounding_body""",
    "candidate_A": """\
Use the following question-specific rubric to award marks. Treat each rubric item on its own: give its marks
when the answer achieves what the item asks for, even with a different approach, different names, or code that
would not compile, and give part of its marks when the answer achieves part of it. Mistakes in one part do not
cancel the marks earned in another. Apply any deductions the rubric specifies and do not invent criteria. Give 0
only when nothing in the answer earns marks.
RUBRIC:
$grounding_body""",
    "candidate_B": """\
Use the following question-specific rubric to award marks. Treat each rubric item on its own: give its marks
when the answer achieves what the item asks for, even with a different approach, different names, or code that
would not compile, and give part of its marks when the answer achieves part of it. Mistakes in one part do not
cancel the marks earned in another. Apply any deductions the rubric specifies and do not invent criteria. Give 0
only when nothing in the answer earns marks.
RUBRIC:
$grounding_body""",
    "candidate_C": """\
Use the following question-specific rubric to award marks. Treat each rubric item on its own: give its marks
when the answer achieves what the item asks for, even with a different approach, different names, or code that
would not compile, and give part of its marks when the answer achieves part of it. Mistakes in one part do not
cancel the marks earned in another. Apply any deductions the rubric specifies and do not invent criteria. Give 0
only when nothing in the answer earns marks.
RUBRIC:
$grounding_body""",
    "candidate_D": """\
Use the following question-specific rubric to grade the answer. Start from the full marks and take away only the
marks the answer does not earn: an item keeps its marks when the answer achieves what it asks for, even with a
different approach, different names, or code that would not compile, and keeps part of them when the answer
achieves part of it. Mistakes in one part do not cancel the marks earned in another. Apply any deductions the
rubric specifies and do not invent criteria. The score is 0 only when the answer earns none of the marks.
RUBRIC:
$grounding_body""",
    "candidate_E": """\
Use the following question-specific rubric to award marks, as a teacher grades a written exam. Treat each rubric
item on its own: give its marks when the answer achieves what the item asks for, even with a different approach,
different names, or code that would not compile, and give part of its marks when the answer achieves part of it.
Mistakes in one part do not cancel the marks earned in another. An answer with the right idea but incomplete or
faulty code still earns a substantial part of the marks. Apply any deductions the rubric specifies and do not
invent criteria. Give 0 only to an answer that is blank, irrelevant, or wrong throughout.
RUBRIC:
$grounding_body""",
}

REFERENCE = {
    "strict": """\
Use the following reference answer as the standard of a fully-correct response. The student
answer need not match it word-for-word; judge semantic equivalence.
REFERENCE ANSWER:
$grounding_body""",
    "partial_credit": """\
Use the following reference answer as the standard of a fully-correct response. The student
answer need not match it word-for-word; judge semantic equivalence. A partially correct answer
earns partial marks; give 0 only when nothing in the answer is correct.
REFERENCE ANSWER:
$grounding_body""",
}

ANSWER = {
    "question": """\
QUESTION:
$question

STUDENT ANSWER:
$answer""",
}

OUTPUT = {
    "holistic": """\
Return ONLY a single JSON object and nothing else (no markdown, no commentary):
{"score": <number between 0 and $max>}""",
    "criterion": """\
Score EACH rubric criterion, then give the total. Return ONLY a single JSON object and
nothing else (no markdown, no commentary):
{"criteria": [{"criterion": "<short label>", "score": <number>}], "total": <number between 0 and $max>}""",
    "partial_credit_justified": """\
First justify the score in at most two sentences, naming what the answer gets right and what it
misses; then give the score. Return ONLY a single JSON object and nothing else (no markdown, no
commentary), with the justification first:
{"justification": "<at most two sentences>", "score": <number between 0 and $max>}""",
    "code_prompt": """\
First state, in at most two short sentences, what the answer does correctly and which rubric items it earns
marks for; then give the score. If you name anything that earns marks, the score must be above 0. Return ONLY a
single JSON object and nothing else (no markdown, no commentary), with the statement first:
{"credit": "<at most two sentences>", "score": <number between 0 and $max>}""",
    "candidate_B": """\
Return ONLY a single JSON object and nothing else (no markdown, no commentary), listing the marks the answer
earns on each rubric item and then the total score:
{"items": [{"item": "<short label>", "marks": <number>}], "score": <number between 0 and $max>}""",
    "candidate_C": """\
First state, in at most two short sentences, what the answer does correctly and which rubric items it earns
marks for; then give the score. If you name anything that earns marks, the score must be above 0. Return ONLY a
single JSON object and nothing else (no markdown, no commentary), with the statement first:
{"credit": "<at most two sentences>", "score": <number between 0 and $max>}""",
    "whole_exam": """\
The EXAM below contains several questions, each with the student's answer. Grade EVERY
question. Return ONLY a single JSON object and nothing else, with one entry per question
(use the question_id shown for each):
{"answers": [{"question_id": "<id>", "score": <number>}]}""",
}
