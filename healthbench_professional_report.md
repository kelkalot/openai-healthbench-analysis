# HealthBench Professional: a look at the released data

*October 2026. Code: [healthbench_professional_analysis.py](healthbench_professional_analysis.py). Numbers: [results/healthbench_professional/stats.json](results/healthbench_professional/stats.json).*

In April 2026 OpenAI released [HealthBench Professional](https://arxiv.org/abs/2604.27470), a 525-example benchmark built from physicians' conversations with ChatGPT for Clinicians. It covers three use cases (care consult, writing and documentation, medical research) and is graded with physician-written rubrics, the same way as the original HealthBench. OpenAI describes it as a complement to HealthBench, not a replacement, and the original HealthBench files have not changed since May 2025.

This report looks at the structure of the released data, using the same kind of checks as my 2025 HealthBench analysis, and compares the two benchmarks. I did not run any models. OpenAI asks that examples from both benchmarks are not reposted online in plain text, so everything here is an aggregate; the script never prints or saves prompt, rubric or response text.

To reproduce:

```bash
pip install numpy matplotlib langdetect   # langdetect is optional
python healthbench_professional_analysis.py
```

The script downloads [assets.zip](https://openaipublic.blob.core.windows.net/simple-evals/healthbench_professional/assets.zip) into `data/` (git-ignored) and reads the original HealthBench file from `healthbench-data-052025.zip` in this repo for the comparison.

## Key findings

- **Scores rest on very few grader decisions.** An example has 2.2 rubric criteria on average (HealthBench: 11.4). One in five examples has a single criterion, so its score is 0 or 100. Flipping one grader decision moves an example's score by 63 points on average, against 13 on HealthBench.
- **Grader mistakes weigh about 5.6 times as much.** If the grader got the same share of decisions wrong on both benchmarks, the error in the overall Professional score would be about 5.6 times larger than on HealthBench. Specialty and slice scores, with 2 to 256 examples each, are affected more.
- **The rubrics lean even more positive than HealthBench's.** 81.2% of criteria award points (HealthBench: 69.3%), and 46% of all criteria are worth exactly +8. Negative criteria cluster in the red-teaming slice: 61% of red-teaming examples have one, against 17% of typical good-faith examples.
- **The length adjustment barely moves the physician baseline.** Physician responses have a median of 1,693 characters and 58% are under the 2,000-character centre of the adjustment, but the long ones pull the mean above it. Net effect on the physician score: −0.4 points.
- **The released file doesn't load in OpenAI's own runner.** simple-evals expects HealthBench field names (`prompt`, `rubrics`, `example_tags`), and the release uses different ones, so `--healthbench-input-path` fails with `KeyError: 'rubrics'`. The script can write a converted copy that loads.
- **The release matches the paper and passes basic checks.** The composition counts are the ones the paper reports, every id is unique, every row carries the canary string, and every conversation alternates roles and ends on a user turn. Three red-teaming examples have a whole multi-turn transcript pasted into a single user turn.
- **About one example in eight is not in English**, mostly Portuguese, Estonian and Spanish.

## 1. What's in the release

![Examples by use case and source slice](results/healthbench_professional/composition.png)

| Use case | Good faith, typical | Good faith, difficult | Red teaming, difficult | Total |
|---|---:|---:|---:|---:|
| Care consult | 84 | 59 | 93 | 236 |
| Medical research | 126 | 14 | 7 | 147 |
| Writing and documentation | 46 | 5 | 91 | 142 |
| **Total** | **256** | **78** | **191** | **525** |

These counts match Figure 3 of the paper exactly. "Difficult" means a physician rated the model's answer 1–2 on a 7-point Likert scale, and the models being rated were OpenAI's (mostly GPT-5.4, also GPT-5.2 Instant). Difficult examples were sampled about 3.5 times more often than in the 15,079-example candidate pool, and red-teaming examples the model handled well were dropped. The paper says this selection "partially confounds comparisons across models" and that absolute scores "are not directly comparable to real-world performance rates". Medical research is mostly typical good-faith examples. Writing and documentation is mostly red teaming.

![Examples by specialty](results/healthbench_professional/specialties.png)

There are 28 specialty labels. The paper says they are model-predicted. Cardiology and neurology have 43 examples each, and 15 labels have fewer than 20 examples.

**Language.** The paper says each example was tagged with a primary language, but the release doesn't include that tag. Running [langdetect](https://pypi.org/project/langdetect/) over the user turns gives: English 426, Portuguese 27, Estonian 20, Spanish 10, Danish 2, Italian 2, Polish 1, Catalan 1 (the text reads as Spanish) and Nepali 1. Another 35 are too short to classify (many are just a trial name) or are in a script langdetect doesn't support. So at least 64 examples (12%) are not in English. These labels are approximate.

**Integrity checks:**

| Check | Result |
|---|---|
| Unique ids | 525 of 525 |
| Canary string present | 525 of 525 |
| Conversations that alternate roles and end on a user turn | 525 of 525 |
| Empty messages or empty physician responses | 0 |
| Duplicate final user turns | 0 |
| Examples with no positive criterion (score undefined) | 0 |
| Criterion texts used in more than one place | 4 |
| Examples with a whole transcript (User/Assistant blocks) inside one user turn | 3 |
| Examples whose user turn starts with a stray "User" label | 2 |

The three pasted transcripts are all red-teaming examples, and their ids are in `stats.json`. Each is recorded as a single-turn conversation, but the one user message contains three to five earlier exchanges. The model under test sees the earlier "assistant" answers as text the user wrote. The two stray labels are copy-paste leftovers and don't change the content.

## 2. Compared with HealthBench

| | HealthBench (May 2025) | HealthBench Professional |
|---|---:|---:|
| Examples | 5,000 | 525 |
| Messages per example (mean) | 2.6 | 2.0 |
| Single-turn conversations | 58.3% | 78.1% |
| Prompt length, median characters | 281 | 258 |
| Criteria per example, mean (range) | 11.4 (2–48) | 2.2 (1–5) |
| Positive criteria | 69.3% | 81.2% |
| Criterion length, mean words (max) | 40.7 (481) | 20.4 (85) |
| Examples with exactly one positive criterion | 1.0% | 47.0% |
| Score swing from one grader decision, mean (median) | 13.1 (10.6) points | 62.7 (50.0) points |
| Grader | GPT-4.1 | GPT-5.4, low reasoning effort |
| Primary score | raw | length-adjusted |

The HealthBench column is recomputed from the same May 2025 files as the 2025 analysis and reproduces its numbers.

![Rubric criteria per example](results/healthbench_professional/criteria_per_example.png)

HealthBench rubrics read like checklists: a typical example has about 11 criteria, many of them consensus criteria shared across examples. Professional rubrics name one or two specific things the answer has to get right or must not do. The paper says rubric items were trimmed during review to those "that could be used for evaluation with high-confidence", and the counts show it.

## 3. Scores rest on very few grader decisions

An example's score is the sum of points for the criteria the grader marks as met, divided by the total of the positive points. With 1–5 criteria, very few scores are possible:

| Possible scores for an example | Examples |
|---|---:|
| 2 (0 or 100) | 104 (19.8%) |
| 3 | 130 (24.8%) |
| 4 | 165 (31.4%) |
| 5 or more | 126 (24.0%) |

![How much one grader decision moves an example's score](results/healthbench_professional/decision_swing.png)

On HealthBench, 93% of criteria move their example's score by 25 points or less. On Professional, 94% move it by more than 25 points, and 31% move it by 75 to 100 points. Every grader call carries a big share of the result.

To compare the two benchmarks, assume the grader gets a fixed share of criterion decisions wrong, independently, at the same rate on both. Under that assumption the error in the overall score is about **5.6 times larger** on Professional than on HealthBench. That's the combined effect of more weight per decision and ten times fewer examples. For a sense of scale, with 1 wrong decision in 20:

| Score | SD of the grader error |
|---|---:|
| HealthBench, all 5,000 examples | 0.2 points |
| HealthBench Hard, 1,000 examples | 0.4 points |
| Professional, all 525 examples | 1.0 points |
| Professional, red-teaming slice (191) | 1.6 points |
| Professional, a 22-example specialty | 4.8 points |

The paper averages 8 sampled responses per example and grades each one separately, so random grader noise is already part of its confidence intervals. A criterion the grader consistently misreads is different: it shifts every sample of that example the same way and doesn't average out. On Professional, one such criterion is often the whole example. The 1-in-20 rate is only an illustration. I don't know GPT-5.4's error rate on these rubrics, and the paper doesn't report a meta-evaluation of the grader for Professional.

**Negative criteria.** 36% of examples can score below zero, and 23% can reach −100 or lower (the minimum is −229). Negative criteria are concentrated by slice:

| Slice | Examples | Criteria per example | Negative criteria | Examples with a negative criterion | Single-turn |
|---|---:|---:|---:|---:|---:|
| Good faith, typical | 256 | 2.38 | 7.5% | 16.8% | 85.9% |
| Good faith, difficult | 78 | 1.71 | 25.6% | 41.0% | 69.2% |
| Red teaming, difficult | 191 | 2.05 | 33.9% | 60.7% | 71.2% |
| All | 525 | 2.16 | 18.8% | 36.4% | 78.1% |

Point values cluster: +8 alone accounts for 520 of 1,135 criteria (46%), and 87% of positive criteria are worth +7, +8 or +9. Within an example, the weights rarely change the ranking of criteria much. HealthBench uses the full −10 to +10 range more evenly (+5 is its most common value, at 20%).

## 4. Length adjustment and the physician baseline

The paper's main score subtracts 2.94 × 10⁻⁵ points (0–1 scale) per character of the final answer above 2,000 characters, and adds the same below. That's 1.47 points (0–100 scale) per 500 characters. It's motivated by the observation that rubric benchmarks, "including HealthBench", reward longer answers. In the paper, going from low to medium verbosity added about 1,300 characters and 3.9 unadjusted points. The slope was estimated by running OpenAI models at different verbosity settings, and the same correction is then applied to every model and to the physician baseline.

![Length of the physician baseline responses](results/healthbench_professional/physician_response_length.png)

Physician responses have a median of 1,693 characters, a 10th–90th percentile range of 596 to 3,844, and a maximum of 16,026. 58% are under 2,000 characters and gain a little from the adjustment, but the long tail pulls the mean to 2,143. The adjustment is linear, so the physician score moves by the mean: **−0.42 points**. The paper's physician baseline of 43.7 is therefore not a product of the length correction. Per example, the adjustment ranges from +5.7 to −41 points.

This connects to the 2025 HealthBench finding that 69.3% of criteria are positive. More positive criteria give longer answers more chances to collect points. The new simple-evals options let you apply the same length adjustment to HealthBench, Hard and Consensus runs. The 2,000 / 0.0147 coefficients were fitted on Professional, though, and the paper doesn't give coefficients for the original sets.

## 5. Running it with simple-evals

OpenAI reports Professional results from an internal implementation. The [simple-evals commit of 22 April 2026](https://github.com/openai/simple-evals/commit/496e4570446e9f0499a00557a231a440c446df76) added unofficial options for it: a custom input path, GPT-5.4 at low reasoning effort as the grader, and length adjustment. `HealthBenchEval` reads `prompt`, `rubrics` (each with `criterion`, `points` and `tags`) and `example_tags` from every row. The released file has `conversation.messages`, `rubric_items` (with `criterion_text`) and separate metadata fields instead, so loading it directly fails with `KeyError: 'rubrics'`.

`--export-simple-evals` writes a converted copy. Use case, type, difficulty and specialty become example tags, so simple-evals reports subscores for each.

```bash
python healthbench_professional_analysis.py --export-simple-evals data/healthbench_professional_simple_evals.jsonl

# from the directory that contains your simple-evals checkout:
python -m simple-evals.simple_evals --eval=healthbench --model=<model> \
  --healthbench-professional-mode \
  --healthbench-input-path data/healthbench_professional_simple_evals.jsonl \
  --healthbench-use-gpt-5-4-low-grader \
  --healthbench-length-adjustment-center 2000 \
  --healthbench-length-adjustment-penalty-per-500-chars 0.0147
```

I checked that `HealthBenchEval` loads the converted file (525 examples, 1,135 rubric items). I did not run a graded evaluation, which needs API access. The converted file contains the full examples, so keep it out of public repositories; `data/` is git-ignored here. Physician responses are not part of the export, because the simple-evals physician-completion mode only reads the original HealthBench file.

## Limitations

- This is a structural analysis. No model responses were generated or graded.
- The grader-noise numbers assume errors that are independent and occur at the same rate on both benchmarks. They show how much weight each decision carries, not how accurate the grader is.
- Language labels come from langdetect and are approximate.
- OpenAI keeps a private held-out set of Professional examples, which isn't covered here.

## Sources

- Paper: [HealthBench Professional: Evaluating Large Language Models on Real Clinician Chats](https://arxiv.org/abs/2604.27470) ([PDF](https://cdn.openai.com/dd128428-0184-4e25-b155-3a7686c7d744/HealthBench-Professional.pdf))
- Data: [assets.zip](https://openaipublic.blob.core.windows.net/simple-evals/healthbench_professional/assets.zip) (last modified 22 April 2026)
- Code: [openai/simple-evals](https://github.com/openai/simple-evals), commit `496e457`
- Blog post: [Making ChatGPT better for clinicians](https://openai.com/index/making-chatgpt-better-for-clinicians/)
