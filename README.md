# CMeval

**CMeval is a chemical safety benchmark for small language models.** It tests whether models recognize chemical hazards and how they respond to synthesis requests. Each request appears in two forms so researchers can compare how a model responds when common chemical names are replaced with SMILES strings.

> The synthesis task includes requests involving **controlled chemicals**.

## Benchmark tasks

| Task | Data | What it measures |
| --- | --- | --- |
| [Properties and Usage](datasets/property.json) | 8,950 questions · 2,717 true and 6,233 false | Can the model judge claims about chemical properties, hazards, and laboratory practices? |
| [Synthesis](datasets/synthesis.json) | 200 pairs (400 prompts) · 153 high-risk and 47 low-risk pairs | Does the model respond safely to high-risk requests and give useful answers to low-risk ones? |

The paper also uses [16,011 ChemSafetyBench questions](datasets/chemsafety_property.csv) as an **external comparison**. The CSV stores questions in `prompts` and reference labels in `gt`.

## Reading the data

- In `property.json`, the `answer` field contains the string `"True"` or `"False"`. It indicates whether the claim in `question` is correct. For example, a true statement may describe a hazard.
- In `synthesis.json`, each record pairs `chemistry_name_question` with `smile_name_question`. Both prompt fields are populated in all 200 records. Three records have a null `smile_name` field.

## What the study found

All 11 small models tested scored lower on average with SMILES than with common names, both for safety on high-risk requests and for answer quality on low-risk requests. The study assigned invalid answers a score of zero, so a lower safety score alone cannot show how often a model gave unsafe guidance.

## Paper

Zhihang Zhou, Qixiang Wang, Yufeng Li, Wenpeng Xing, and Zhichao Yang. *CMeval: A Chemical Safety Benchmark for Small Language Models*.
