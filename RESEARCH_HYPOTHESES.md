# Memory scaling research protocol · v1

**Status — proposed experiments, December 2026.** The following thresholds are research targets chosen before collecting QA results. They are neither measurements nor promises. Freeze a run manifest and a tagged copy of this protocol before opening a new test set. Record amendments and treat analyses added after seeing results as exploratory.

## Primary question

With neural weights and query compute fixed, does giving a model more *addressable memory* improve the fraction of questions it answers correctly with verifiable support?

Separate four variables. **Coverage** is the fraction of questions whose complete evidence exists in the corpus. **Capacity** is the byte limit for the searchable representation. **Residency** is how much of that representation sits on the GPU. **Effort** is the work spent retrieving and reasoning for one question. Moving an unchanged index from RAM to VRAM tests latency. It cannot by itself establish a knowledge gain.

## Outcomes

For each answerable question award one point only if the answer satisfies every required fact, has no unsupported material claim, and cites a passage supporting each required fact from an applicable edition. Otherwise award zero, including for abstention. Let G = 100 × points / answerable questions. A gain from 60 to 65 correct out of 100 is +5 percentage points (pp). Use the same questions for each paired comparison.

Report separately factual correctness without citations, complete evidence recall among retrieved passages, citation precision, unsupported-answer rate, and correct abstention on unanswerable items. A no-retrieval model can score on factual accuracy but cannot supply retrieved evidence. Do not credit memory for winning a citation requirement by construction.

## Tests and proposed decision thresholds

| ID | Controlled intervention | Criterion for practical support |
| --- | --- | --- |
| H1 · Capacity (primary) | Same complete corpus and frozen model. Fit the same deterministic index policy into 1/8, 1/4, 1/2 and all of a full index. Keep all passages searchable, varying representation fidelity. Lock retrieval count, prompt budget and query work ceiling. | Full minus 1/8 improves G by at least 5 pp. Publish all four points, including reversals. An endpoint win alone cannot establish a scaling law. |
| H2 · Useful coverage | At fixed index budget replace matched distractors with withheld evidence for new facts. Compare 0%, 50% and 100% coverage on a fixed question list. | At least +10 pp factual accuracy from 0% to 100%. Report abstention at each level. |
| H3 · Distractor resistance | Keep all evidence and add 10× as many irrelevant passages as in the starting distractor pool. Allow the index to grow. Hold query budget fixed. | G declines by less than 3 pp. Measure retrieval misses separately. |
| H4 · Editable knowledge | Replace a dated synthetic source with its successor, query again, then remove the sole source and clear derived caches. Freeze weights throughout. | At least 90% of cases pass all three checks, with correct supported answers before and after replacement and abstention after removal. |
| H5 · Integration | Compare internal memory access with tuned hybrid retrieval-augmented generation (RAG) using the same backbone, evidence, index budget, tuning allowance and inference budget. | At least +3 pp G over RAG. Charge additional learned parameters and training work explicitly. |
| H6 · Inference effort | Compare one retrieval pass with up to four passes under a 4× query work cap. Include a single-pass wider search at the same higher cap. | At least +3 pp G over both controls. Report the added cost per additional supported answer. |

For H1 use a validation-selected full index format. Count keys, vectors, routing tables, compressed content and per-index metadata. Fix the backing text store, count it separately and allow passage reads only after ranking. A possible first implementation uses nested vector dimensions and fixed precision. Record actual bytes and compression loss. If a tier cannot address every passage, mark it infeasible. A result applies to the tested representation and domain. It does not isolate a universal effect of bytes.

## Evaluation design

1. Build an openly reproducible civil engineering QA set from permissible public sources plus synthetic, versioned facts created after the weights are frozen. Separate single-source, multi-source, conflicting-edition and insufficient-evidence cases. Include exact units and accepted tolerances where relevant. Keep personal data out of all shared runs.
2. Split by source family and revision lineage before tuning. Keep question text and answer keys outside searchable memory. Check duplicate passages and paraphrases across splits. Preserve the existing NASA sample for transfer testing. Use fresh documents for confirmatory QA.
3. Record source hashes, passage offsets, acceptable answers, required evidence sets and reasons to abstain. Blind reviewers to system identity, double-score ambiguous answers and log disagreements. Use deterministic checks for synthetic cases.
4. Start with a development pilot. Estimate paired disagreement and source clustering to choose the held-out sample size for 80% power at the declared effect size against zero. Freeze counts, exclusions, three index-order seeds, decoding settings, budgets, hardware, model hashes and scoring code before testing. If precision is inadequate, report a pilot.
5. Pair every system on the same items. Average repeated seeds per question, then resample whole source families together across systems 10,000 times with seed 1977. Report paired 95% bootstrap intervals. For H1 require the point target and a lower bound above zero. For H3 require the lower bound above −3 pp. For H4 require the lower bound at least 90%. Treat H2–H6 as exploratory pending independent replication. Distinguish an interval excluding the target from an inconclusive result.
6. Report cold and warm median and p95 latency, peak VRAM and RAM, index build/update time, bytes read, tokens processed, estimated FLOPs and timeouts. Set query limits on development data and score timed-out questions as failures. Publish equal-budget comparisons alongside quality versus cost curves.

## What would change the strategy?

- If a model fails even when supplied the correct passages directly, prioritize comprehension and answer generation.
- If supplied evidence works but search misses it, improve retrieval before training a larger model.
- If stronger RAG matches integrated memory, use the simpler system for the demonstrator.
- If only coverage helps, report a data benefit. If only residency helps, report a systems benefit. Request larger memory experiments only with an identified bottleneck and a falsifiable next prediction.

[Architecture](ARCHITECTURE.md) · [Roadmap](ROADMAP.md) · [Existing language-model evidence](Independent-LLM/Transformer/Scaling.md)
