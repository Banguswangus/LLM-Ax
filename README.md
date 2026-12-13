# LLM Ax · Memory-first language model research

[Vision](VISION.md) · [Research hypotheses](RESEARCH_HYPOTHESES.md) · [Architecture](ARCHITECTURE.md) · [Roadmap](ROADMAP.md)

Our mission is to build an **open-weight, memory-dense language model** that runs on your computer and becomes useful in your particular field through the knowledge you give it.

Imagine importing your engineering notes, manuals and project history into a local library. When you ask a question, LLM Ax would retrieve relevant passages, explain how they apply and point you back to the source. Updating a manual should be as simple as replacing a file, without retraining the model.

By *memory-dense*, we mean a small neural model with access to a large, searchable body of knowledge. We want to spend computation on understanding the task while keeping specialized facts in memory that you can inspect, update and remove.

## The experiment

**Can a frozen model answer more questions correctly, with verifiable evidence, as we increase its searchable memory?**

Our 32 GB RTX 5090 is the proof-of-concept platform. We will vary index capacity, useful information, GPU residency and reasoning time separately. We are willing to spend more compute for measurable gains in answer quality. A larger high-performance computing (HPC) experiment would test whether those gains persist beyond a single device.

## Privacy by design

The goal is to keep your documents, indexes, prompts and inference on your device. Importing your data should never require sending it to a hosted model. Keep personal files outside this public repository and any cloud-synced folders. The current research code uses public datasets. A private document importer and a complete personal assistant are still in development.

## What works today

We trained 10M and 49M parameter transformer pilots from random initialization using civil aviation text. We are testing how much local retrieval helps when model size and compute are limited. The current experiments use exact sequences of tokens or bytes as lookup keys. A full document search and citation system is a future milestone.

On five held-out aviation documents, the 10M model with retrieval predicted text better than the 49M model alone. The [pilot study](Independent-LLM/Transformer/Scaling.md) reports canonical-sequence bits per byte, where lower is better.

| Model | Without retrieval | With n-gram retrieval |
| --- | ---: | ---: |
| 10.2M | 1.304 | 1.179 |
| 49.3M | 1.267 | 1.160 |

These results measure text prediction. Whether more memory improves factual answers or beats conventional retrieval-augmented generation (RAG) remains open. Generated answers are unreliable. These checkpoints are unsuitable for flight or maintenance decisions.

**Next milestone** — Build a 40-question development benchmark and compare answers with and without the correct source passages supplied. This will tell us whether the model can use evidence before we invest in more sophisticated search.

## Research and code

| Explore | Contents |
| --- | --- |
| [Research lab](Independent-LLM/README.md) | Setup, experiments and the local dashboard |
| [Aviation transformer](Independent-LLM/Transformer/README.md) | Model architecture, training and evaluation |
| [Scaling study](Independent-LLM/Transformer/Scaling.md) | 10M and 49M pilot results |
| [Memory experiments](Independent-LLM/Fast_Memory.md) | GPU lookup, retrieval costs and controls |
| [Data pipeline](Independent-LLM/DataPipeline/README.md) | Offline verification, filtering and splits |
| [Research journal](Independent-LLM/Research_Journal.md) | Papers, hypotheses and reproducibility notes |

## Weights and data

The [10M checkpoint](Independent-LLM/Transformer/runs/aviation-v1/best.pt) is included in the repository. See [releases](https://github.com/Banguswangus/LLM-Ax/releases) for larger checkpoints. The original source documents and reversible token archives stay local. Experiments that load those archives require rebuilding them from the documented public sources in a separate output directory. The offline verifier requires the pinned source versions.
