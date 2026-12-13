# Architecture

## Running today

The [offline builder](Independent-LLM/DataPipeline/build.py) verifies pinned aviation sources, filters documents and creates training, validation and test splits. It trains byte BPE on training text only. The NASA collection stays separate.

The [transformer](Independent-LLM/Transformer/model.py) uses a tied embedding and output matrix. The 10M and 49M pilots use a 4,096-entry vocabulary. The [retrieval experiment](Independent-LLM/Transformer/memory.py) freezes the transformer, builds an index from training tokens and fits a small mixing gate separately.

```text
previous tokens ──┬── transformer ───── next-token probabilities ──┐
                  └── n-gram lookup ─── memory probabilities ──────┴── gated mixture
```

For candidate token t, the mixture is P(t) = (1 − w) N(t) + w M(t). N and M are the neural and memory distributions. A sigmoid gate produces the memory weight w between zero and one. If N(t) = 0.2, M(t) = 0.6 and w = 0.25, the result is 0.3. This lets familiar sequences influence prediction. It provides no document-level proof that a generated claim is correct.

## Proposed evidence path

```text
local sources → versioned passages → lexical + semantic indexes
                                              ↓
question → retrieve → rank → evidence bundle → reasoning → check claims → answer
                       ↑                          │                       or abstain
                       └── follow-up search ──────┘
```

| Proposed component | Contract and measurement |
| --- | --- |
| Source store | Assign source ID, revision, content hash, permissions and passage offsets. Preserve the original so a citation can be checked. |
| Memory index | Build a named snapshot under a byte cap. Return ranked passage IDs, scores, snapshot ID and resource counters. Benchmark exact, lexical, semantic and hybrid retrieval independently. |
| Evidence assembler | Resolve permitted source versions, remove duplicates, preserve conflicting evidence and enforce a context budget. Treat retrieved text as data, never as authorization to act. |
| Reasoning and verification | Start with conventional prompt-based RAG. Track unsupported claims, search for missing evidence within a work budget and abstain when support remains insufficient. |
| Experimental integration | Test a learned intermediate-layer query and gated read from the same index. Freeze the backbone for the first ablation. Report added parameters and training costs. |
| Update and removal | Invalidate superseded passages, indexes and caches. Test stale reads after replacement, deletion and process restart. |

## Storage and scaling

Keep canonical documents on SSD, stage searchable representations in system RAM and place selected tables or vectors in GPU memory. These are proposed placements. Run identical queries against the same index across tiers to measure transfer cost and latency. Keep logical index size independent of GPU residency. Later, shard by stable passage ID across devices, merge ranked candidates and measure communication overhead and retrieval agreement with one device.

## Experimental controls

Use the same frozen backbone for no retrieval, supplied correct passages, conventional RAG and integrated memory. The supplied-passage condition isolates comprehension. A capable external open-weight model can provide a separate practical comparison. Keep the tied BPE model as the tokenizer control. Compare byte patches independently so tokenization changes cannot explain a memory result.

[Formal comparisons](RESEARCH_HYPOTHESES.md) · [Current experiments](Independent-LLM/Fast_Memory.md)
