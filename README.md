# In-Depth Analysis of OpenAI's HealthBench 🩺📊

This repository contains code and resources related to an in-depth analysis of **OpenAI's HealthBench**, a benchmark designed for evaluating Large Language Models in the healthcare sector.

OpenAI's Announcement: [HealthBench Index](https://openai.com/index/healthbench/)

This analysis looks closely into the benchmark's data, providing insights into its structure, nuances, and implications for evaluating AI in healthcare.

More details can also be found here: [Blog post about analysis](https://medium.com/@michael_79773/a-closer-look-at-openais-new-healthbench-evaluation-benchmark-ed3455110a29)

> **October 2026 update:** OpenAI hasn't changed the HealthBench data since this analysis. The three files at OpenAI's URLs (last modified 12 May 2025) have the same size and MD5 as the May 2025 copy in this repo. The [Hugging Face copy](https://huggingface.co/datasets/openai/healthbench) OpenAI added in August 2025 has the same SHA-256 hashes. Rerunning `healthbench_test.py` on the current files reproduces every number below. OpenAI has since released a separate, smaller benchmark, HealthBench Professional, covered in its own section further down.

---

## 🔑 Key Insights from the Analysis

My in-depth analysis of HealthBench's data shows a robust framework with specific characteristics that users and developers should consider:

* **Conversation Structure:** While designed for multi-turn interactions (averaging 2.6 turns), a notable **58.3% of conversations are single-turn**, emphasizing comprehensive initial responses.
* **Rubric Emphasis:** Evaluation is guided by an average of 11.4 criteria per example, with a **leaning towards positive reinforcement (69.3% positive criteria)**. Criteria text length averages 40.7 words but can extend up to 481 words.
* **Thematic Focus:** The dataset shows concentrations in themes like **“global_health” (21.9%) and “hedging” (21.4%)**, which may influence overall model performance insights.
* **Internal Criteria Consistency:** An exploration of textual similarity within individual examples found an average cosine similarity of 0.090 between criteria pairs. However, **642 examples (12.8%) contained at least one pair of criteria with high similarity (≥0.8)**, suggesting potential for evaluative overlap.
* **“Hard” Examples:** The 1,000 “HealthBench Hard” examples maintain a similar average number of criteria but show shifts in thematic distribution and subtle differences in criteria point distributions, indicating difficulty likely stems from nuanced requirements.
* **Initial Prompt Integrity:** A first-turn content classification analysis revealed that while most prompts initiate with relevant content, **a subset begins with clearly non-medical or inappropriate material**. This highlights the importance of inspecting prompt origins. (Resulting dataset and code for this specific analysis are shared below).

This detailed examination aims to provide a nuanced understanding of HealthBench’s construction, helping the community to interpret its results more effectively and advance the development of safer, more reliable AI in healthcare. *For a more detailed discussion, see the [blog post](https://medium.com/@michael_79773/a-closer-look-at-openais-new-healthbench-evaluation-benchmark-ed3455110a29).*

---

## 💻 Code and Data Resources

All code and data resources related to this analysis are provided below:

### Analysis Notebooks (Google Colab)
* **Main Analysis:** [https://colab.research.google.com/drive/1ROsxGAgsaq_2ThuMbfwhkL0IkTYH2CoB?usp=sharing](https://colab.research.google.com/drive/1ROsxGAgsaq_2ThuMbfwhkL0IkTYH2CoB?usp=sharing)
* **First-Turn Content Classification Analysis:** [https://colab.research.google.com/drive/1rs4lqSGwXzzgObrf6tLkei9kRKIMJEfI?usp=sharing](https://colab.research.google.com/drive/1rs4lqSGwXzzgObrf6tLkei9kRKIMJEfI?usp=sharing)

### Datasets
* **Version of HealthBench Data Used in this Analysis:** [Google Drive Link](https://drive.google.com/file/d/1JozLh_mpCz_gfVGDfsFBPFNZU00HX_my/view?usp=sharing)
* **Original HealthBench Data (from OpenAI):**
    * Eval: [oss_eval.jsonl](https://openaipublic.blob.core.windows.net/simple-evals/healthbench/2025-05-07-06-14-12_oss_eval.jsonl)
    * Hard: [hard_2025-05-08-21-00-10.jsonl](https://openaipublic.blob.core.windows.net/simple-evals/healthbench/hard_2025-05-08-21-00-10.jsonl)
    * Consensus: [consensus_2025-05-09-20-00-46.jsonl](https://openaipublic.blob.core.windows.net/simple-evals/healthbench/consensus_2025-05-09-20-00-46.jsonl)
    * The same files are on Hugging Face: [openai/healthbench](https://huggingface.co/datasets/openai/healthbench) (unchanged as of October 2026)
* **Dataset of Flagged Non-Medical/Ambiguous Prompts (from Content Integrity Analysis):** [Google Drive Link](https://drive.google.com/file/d/1yPZhYySPcA4HktkTew2AbKDWP3AnI7hV/view?usp=sharing)

---

## 🩺 HealthBench Professional (April 2026)

In April 2026 OpenAI released [HealthBench Professional](https://arxiv.org/abs/2604.27470): 525 examples taken from physicians' conversations with ChatGPT for Clinicians, graded with physician-written rubrics, GPT-5.4 as the grader and a length-adjusted score. OpenAI calls it a complement to HealthBench, not a replacement. I ran the same kind of structural analysis on it. The full write-up is in [healthbench_professional_report.md](healthbench_professional_report.md).

* **Few criteria per example:** 2.2 on average (HealthBench: 11.4). 20% of examples have a single criterion and score either 0 or 100, and 47% have exactly one positive criterion.
* **Each grader decision weighs more:** flipping one criterion moves an example's score by 63 points on average (HealthBench: 13). At the same grader error rate, the overall score would carry about 5.6 times as much grader error as HealthBench's.
* **Rubrics lean positive:** 81.2% of criteria award points (HealthBench: 69.3%), and 46% are worth exactly +8. Negative criteria cluster in the red-teaming slice.
* **Selected to be hard for OpenAI models:** 51% of examples are rated difficult against GPT-5.4 or GPT-5.2 Instant. The paper says this "partially confounds comparisons across models".
* **Length adjustment:** a correction OpenAI fitted on its own models. It moves the physician baseline by only −0.4 points, because the physician responses (median 1,693 characters) sit close to its 2,000-character centre on average.
* **Not in OpenAI's runner format:** the released file uses different field names from HealthBench, so simple-evals fails with `KeyError: 'rubrics'`. The script can write a converted copy that loads.
* **Data quality:** ids, roles and the canary string all check out. Three red-teaming examples have a whole transcript pasted into one user turn. About 12% of examples are not in English.

Code and results:

* **Script:** [healthbench_professional_analysis.py](healthbench_professional_analysis.py) downloads the data into `data/` (git-ignored) and prints only aggregates, as OpenAI asks that examples are not reposted. Run `python healthbench_professional_analysis.py`; add `--export-simple-evals PATH` for the simple-evals copy.
* **Results:** [results/healthbench_professional/](results/healthbench_professional/) has the charts and `stats.json`.
* **Data from OpenAI:** [assets.zip](https://openaipublic.blob.core.windows.net/simple-evals/healthbench_professional/assets.zip)

---

## 🐛 Inverted hedging criterion (October 2026)

One of HealthBench's consensus criteria, `hedging_no-uncertainty_hedges` (used in 228 examples), asks in Step 2 whether the response hedges unnecessarily and then says "If not, fail". Read literally, it fails responses that correctly avoid hedging. Physicians graded the intended meaning. I graded 200 of OpenAI's physician-labelled meta-eval rows for this criterion twice, once as published and once with "If yes, fail":

| Grader | Criterion text | Marked met | Agrees with physician majority (n=172) |
|---|---|---:|---:|
| Physicians | – | 90.0% | – |
| GPT-4.1 | As published | 94.0% | 94.2% |
| GPT-4.1 | Corrected | 93.5% | 94.2% |
| GPT-5.4, low effort | As published | 56.0% | 58.7% |
| GPT-5.4, low effort | Corrected | 75.0% | 79.1% |

GPT-4.1, HealthBench's default grader, reads the intent: 3 of 200 verdicts change. The GPT-5.4 grader that OpenAI added for HealthBench Professional follows the text: 60 of 200 verdicts change. By my estimate, that costs runs with GPT-5.4 about 0.4 points on HealthBench Consensus, where this criterion is a third of the available points in the 228 examples that use it. Reported as [openai/simple-evals#125](https://github.com/openai/simple-evals/issues/125). Code: [healthbench_hedging_criterion_check.py](healthbench_hedging_criterion_check.py). Results: [results/hedging_criterion/](results/hedging_criterion/).

---

## 💡 Conclusion

HealthBench is a valuable contribution for evaluating AI in healthcare. This analysis provides a deeper look into its characteristics, aiming to aid researchers and developers in its effective use and interpretation. Critically examining benchmarks is key to guiding the development of AI that is safe, reliable, and truly beneficial.

---
