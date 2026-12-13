# LLM Ax research roadmap

The [vision](VISION.md) sets the long-term goal. The [research protocol](RESEARCH_HYPOTHESES.md) defines the decision rules. Progress depends on measured results. A larger model or machine is an experimental choice.

## Completed foundation

- Independent byte BPE, byte-patch and binary-code experiments with a tied BPE control.
- 10M and 49M aviation pilots, GPU n-gram retrieval, held-out language-model evaluation and a separate NASA transfer sample.
- Offline ingestion and integrity checks for pinned sources. [Scaling results](Independent-LLM/Transformer/Scaling.md) document the limitations of the current training mix.

## 1 · Establish an answer-quality benchmark — next

Create a development pack of 40 questions, ten each for single-source, multi-source, revision conflict and insufficient evidence. Include gold passages, grading rules and synthetic revision pairs. Keep it separate from the final evaluation. Audit the existing validation overlap and preserve historical scores.

Run no retrieval and supplied correct passages first. If the pilots cannot use supplied evidence, add a capable frozen open-weight reference model to test the retrieval system while improving the independently trained baseline. Publish example successes, failures and a sample-size calculation before locking the test set.

## 2 · Build the local retrieval baseline

Implement versioned passage storage, lexical and semantic search, hybrid ranking and citation checks. Compare the same questions before import, after replacement and after removal. Measure factual accuracy, evidence recall, abstention and stale results. Verify offline behavior with synthetic data before accepting private libraries.

## 3 · Measure memory scaling on the RTX 5090

Run H1–H4 separately. Publish paired results, confidence intervals, actual index bytes, GPU residency, latency and a breakdown of misses. Prioritize the capacity curve. A positive result from adding relevant documents alone supports coverage, not a capacity claim.

## 4 · Test deeper integration and additional computation

Run H5 and H6 against tuned RAG. Compare learned access with prompt-based retrieval and iterative search with wider one-pass search. Keep the simpler option if added complexity produces no repeatable benefit. Package a local demo with visible sources, revisions, abstentions and costs.

## 5 · Prepare the HPC proposal

Release reproducible scripts, manifests, benchmark results, negative findings and a recorded demo. Identify the limiting resource and estimate per-device index size, bandwidth, interconnect traffic, accelerator-hours and stopping conditions. Specify which quality or latency curve a larger allocation would test. Replicate on a second domain before claiming broad applicability.

## Parallel engineering

Continue the 4K–32K BPE sweep as a control study. Preserve [tokenizer experiments](Independent-LLM/Master_Roadmap.md) and the 335M sizing candidate. Gate sustained training on demonstrated comprehension limits, a broader explanatory corpus and resumable checkpoints. No large run is scheduled by this roadmap.
