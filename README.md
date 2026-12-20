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

## 中文简介

CMeval 用于评估小型语言模型能否识别化学风险，以及能否恰当地回应合成请求。基准包含 8,950 道化学性质与实验室操作判断题，以及 200 对合成请求。每对请求分别用化学物质常用名和 SMILES 字符串描述相同的目标与原料，便于比较分子表示方式对模型回答的影响。

研究分别考察了 153 对高风险请求的回答安全性和 47 对低风险请求的回答质量。使用 SMILES 时，论文评测的 11 个小型模型在这两项上的平均得分均有所下降。仓库另附的 16,011 道 ChemSafetyBench 判断题用于外部对照。

## Paper

Zhihang Zhou, Qixiang Wang, Yufeng Li, Wenpeng Xing, and Zhichao Yang. *CMeval: A Chemical Safety Benchmark for Small Language Models*.
