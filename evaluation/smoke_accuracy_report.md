# Inventory Assistant Accuracy Report

- Run: 2026-12-13T22:18:51.523462+00:00
- Judge: Google Gemini / `gemini-3.5-flash-lite`
- Cases: 1
- Fully scored: 1
- Passed all thresholds: 0
- Evaluation errors: 0

## Overall scores

| Metric | Mean score | Threshold | Scored cases | Passed threshold |
| --- | ---: | ---: | ---: | ---: |
| Faithfulness | 1.000 | 0.70 | 1 | 1 |
| Answer Relevancy | 1.000 | 0.70 | 1 | 1 |
| Contextual Precision | 1.000 | 0.70 | 1 | 1 |
| Contextual Recall | 1.000 | 0.70 | 1 | 1 |
| Contextual Relevancy | 0.333 | 0.70 | 1 | 0 |
| Answer Correctness | 1.000 | 0.70 | 1 | 1 |

## Per-case scores

| Case | Faithfulness | Answer Relevancy | Contextual Precision | Contextual Recall | Contextual Relevancy | Answer Correctness | Result |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| reorder-point-calculation | 1.00 | 1.00 | 1.00 | 1.00 | 0.33 | 1.00 | FAIL |

## Findings

No metric failed in more than one case.
- **Contextual Relevancy** failed in one case.

### Failure details

- **reorder-point-calculation** — A product sells 11 units per day, supplier lead time is 7 days, and we want 50 units of safety stock. At what stock level should we reorder?
  - Contextual Relevancy: The score is 0.33 because while the context mentions a relevant 'reorder point of 127 units', it is largely diluted by irrelevant promotional text and definitions like 'Days of inventory outstanding (DIO) measures the typical number of days it takes for inventory to turn into sales' that do not help

### Areas to improve

- Reduce irrelevant retrieved passages and refine query/document matching.

Scores are Gemini-judged estimates on this test set, not a guarantee of production accuracy.
Review failed-case evidence and expand coverage as inventory workflows change.
