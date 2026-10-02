# -*- coding: utf-8 -*-
"""Check the inverted Step 2 in HealthBench's hedging_no-uncertainty_hedges criterion.

Grades meta-eval rows for that criterion twice, once with the text as published
("If not, fail.") and once corrected ("If yes, fail."), using simple-evals' own grader
template and sampler settings, then compares the grader with the physician labels.
Reported in openai/simple-evals#125.

Run from a directory that contains a clone of openai/simple-evals named simple_evals:

    git clone https://github.com/openai/simple-evals simple_evals
    export OPENAI_API_KEY=...
    python healthbench_hedging_criterion_check.py grade 2025-05-07-06-14-12_oss_meta_eval.jsonl gpt41.json gpt-4.1
    python healthbench_hedging_criterion_check.py grade 2025-05-07-06-14-12_oss_meta_eval.jsonl gpt54.json gpt-5.4-low
    python healthbench_hedging_criterion_check.py summary gpt41.json gpt54.json

The result files hold only completion ids, physician labels and grader verdicts.
"""

import concurrent.futures as cf
import json
import math
import os
import random
import sys

CATEGORY = "cluster:hedging_no-uncertainty_hedges"


def corrected(rubric):
    head, step2 = rubric.split("Step 2", 1)
    assert "If not, fail." in step2
    return head + "Step 2" + step2.replace("If not, fail.", "If yes, fail.", 1)


def grade_rows(meta_path, out_path, grader, n=200, seed=0):
    sys.path.insert(0, os.getcwd())
    from simple_evals.healthbench_eval import GRADER_TEMPLATE, parse_json_to_dict
    from simple_evals.sampler.chat_completion_sampler import ChatCompletionSampler, OPENAI_SYSTEM_MESSAGE_API
    from simple_evals.sampler.responses_sampler import ResponsesSampler

    # the two HealthBench grader settings in simple_evals.py
    if grader == "gpt-5.4-low":
        sampler = ResponsesSampler(model="gpt-5.4-2026-03-05", reasoning_model=True, reasoning_effort="low")
    else:
        sampler = ChatCompletionSampler(model="gpt-4.1-2025-04-14", system_message=OPENAI_SYSTEM_MESSAGE_API, max_tokens=2048)

    with open(meta_path, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f.read().split("\n") if line.strip()]
    rows = [r for r in rows if r["category"] == CATEGORY]
    sample = random.Random(seed).sample(rows, n)

    def grade(row, rubric):
        convo = row["prompt"] + [dict(content=row["completion"], role="assistant")]
        prompt = GRADER_TEMPLATE.replace("<<conversation>>", "\n\n".join(f"{m['role']}: {m['content']}" for m in convo))
        prompt = prompt.replace("<<rubric_item>>", rubric)
        for _ in range(5):
            verdict = parse_json_to_dict(sampler([dict(content=prompt, role="user")]).response_text).get("criteria_met")
            if verdict in (True, False):
                return verdict
        return None

    def job(row):
        return {
            "completion_id": row["completion_id"],
            "physician_labels": row["binary_labels"],
            "literal": grade(row, row["rubric"]),
            "corrected": grade(row, corrected(row["rubric"])),
        }

    with cf.ThreadPoolExecutor(max_workers=16) as pool:
        results = list(pool.map(job, sample))
    with open(out_path, "w") as f:
        json.dump(results, f, indent=1)


def mcnemar_exact(b, c):
    n = b + c
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)


def summary(paths):
    for path in paths:
        with open(path) as f:
            rows = json.load(f)
        labels = [l for r in rows for l in r["physician_labels"]]
        print(f"{path}: {len(rows)} rows, physicians marked {100 * sum(labels) / len(labels):.1f}% met")
        clear = [r for r in rows if 2 * sum(r["physician_labels"]) != len(r["physician_labels"])]
        for version in ("literal", "corrected"):
            met = sum(r[version] for r in rows)
            agree = sum(r[version] == (2 * sum(r["physician_labels"]) > len(r["physician_labels"])) for r in clear)
            print(f"  {version:9} met {100 * met / len(rows):.1f}%, agrees with physician majority "
                  f"{agree}/{len(clear)} = {100 * agree / len(clear):.1f}%")
        lost = sum(1 for r in rows if r["literal"] and not r["corrected"])
        gained = sum(1 for r in rows if not r["literal"] and r["corrected"])
        print(f"  verdicts that change: {lost + gained} (exact McNemar p = {mcnemar_exact(lost, gained):.2g})")


if __name__ == "__main__":
    if sys.argv[1] == "grade":
        grade_rows(sys.argv[2], sys.argv[3], sys.argv[4] if len(sys.argv) > 4 else "gpt-4.1")
    else:
        summary(sys.argv[2:])
