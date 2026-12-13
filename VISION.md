# Vision

A specialist should be able to bring a local model a library of documents, ask a question that spans several sources, and inspect the evidence behind the answer. When a source changes, the owner should be able to replace it and see which conclusions change. When evidence is missing, the model should say so.

**LLM Ax investigates whether a fixed neural model can become more useful as its owner gives it more accessible, editable knowledge.** We call this memory-first research. We intend to make the resulting weights available for local use and independent evaluation.

## The experience we want

Consider an engineering team comparing two revisions of a design specification. A useful assistant finds the applicable versions, identifies a changed assumption, connects it to the affected calculation, and cites the relevant sections. If a referenced appendix is missing, it explains what cannot be established. The team can supply the appendix and repeat the question without retraining.

Civil aviation engineering is our first test domain. The research pilots are unsuitable for operational decisions. We will need independent replications in other fields before making general claims.

## Design commitments

- **Quality first.** Spend more computation when it yields more correct, supported answers. Show the cost and let users choose the trade-off.
- **Owner control.** Aim for offline import, indexing, inference, versioning and removal. Keep personal data outside public repositories and synced folders. Local execution alone cannot guarantee privacy. Audit caches, logs, exports and network behavior before making privacy claims.
- **Measurable progress.** Keep strong baselines, publish failed comparisons and distinguish results obtained from better data from results obtained from better architecture.
- **Hardware independence.** Use the 32 GB RTX 5090 to identify limits. Explore hundreds of GB or TB of accelerator memory as future experiments. Consumer availability and continuing quality gains are open questions.

## What would justify an HPC allocation?

A reproducible quality curve, the strongest competing baseline, a measured single-device limitation and a prediction that a larger experiment could disprove. A plateau is useful evidence too. We will identify whether the constraint is missing information, representation quality, model comprehension, bandwidth or memory capacity before proposing a cluster run.

[Research protocol](RESEARCH_HYPOTHESES.md) · [Milestones](ROADMAP.md)
