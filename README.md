# LLM Ax

Our mission is to build an **open-weight, memory-dense language model** that runs on your computer and becomes useful in your particular field through the knowledge you give it.

Imagine importing your engineering notes, manuals and project history into a local library. When you ask a question, LLM Ax would retrieve relevant passages, explain how they apply and point you back to the source. Updating a manual should be as simple as replacing a file, without retraining the model.

By *memory-dense*, we mean a small neural model with access to a large, searchable body of knowledge. We want to spend computation on understanding the task while keeping specialized facts in memory that you can inspect, update and remove.

## Privacy by design

The goal is to keep your documents, indexes, prompts and inference on your device. Importing your data should never require sending it to a hosted model. Keep personal files outside this public repository and any cloud-synced folders. The current research code uses public datasets. A private document importer and a complete personal assistant are still in development.

## What works today

We trained 10M and 49M parameter transformer pilots from random initialization using civil aviation text. We are testing how much local retrieval helps when model size and compute are limited. The current experiments use exact sequences of tokens or bytes as lookup keys. A full document search and citation system is a future milestone.

On five held-out aviation documents, GPU-resident n-gram retrieval reduced the 10M model's canonical-sequence bits per byte by 9.6%. That measures improvement in predicting text. Generated answers remain unreliable. These research checkpoints are unsuitable for flight or maintenance decisions.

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
