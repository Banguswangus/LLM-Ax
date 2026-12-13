# LLM Ax Aero · Single-GPU sizing

The RTX 5090 successfully ran all eight configurations below. These disposable synthetic experiments used 512-token sequences, a tied 4,096-entry head, BF16 autocast, FP32 weights and gradients, fused AdamW and gradient clipping. Each trial ran 10 optimizer steps on random token IDs with seed 333. Throughput uses the median of the last seven synchronized steps. The real 49M experiment below used aviation text.

| Dense parameters | Batch | Allocated GiB | Reserved GiB | Tokens/s | 14-day projection, billions |
|---|---:|---:|---:|---:|---:|
| 10.2M | 8 | 1.40 | 1.48 | 179,296 | 151.8 |
| 49.3M | 8 | 3.65 | 3.76 | 89,169 | 75.5 |
| 120M | 8 | 6.45 | 6.83 | 52,316 | 44.3 |
| 335M | 4 | 9.54 | 9.71 | 21,110 | 17.9 |
| 1.009B | 2 | 17.68 | 19.70 | 8,174 | 6.9 |
| 1.009B | 4 | 21.97 | 22.78 | 10,264 | 8.7 |
| 1.215B | 1 | 18.35 | 19.95 | 4,225 | 3.6 |
| 1.493B | 1 | 22.53 | 24.50 | 3,548 | 3.0 |

These are measured fits, with no search for the failure point. Reserved memory excludes driver and desktop overhead. Each FP32 parameter needs roughly 16 bytes for weight, gradient and two Adam moments. At one billion parameters that alone takes 14.9 GiB. Activations, the memory index, intermediate outputs and longer contexts require additional room. A separate memory table and the proposed MoE architecture are outside these timings. Sparse activation may reduce arithmetic while optimizer storage still scales with total trainable weights.

Projected token exposures = measured tokens/s × 86,400 seconds/day × days × 0.70. The 70% sustained factor is an assumption for overhead and downtime. These are capacity estimates. No multiday throughput was measured. The 49M pilot processed about 85,500 real tokens/s during its training intervals. Validation, preprocessing and checkpointing require additional time. A 335M run at 6.7B tokens would take about 5.2 days under those assumptions. A 1.009B run at 20.2B tokens takes about 32.5 days. Twenty tokens per parameter is an illustrative budget extrapolated from compute-optimal scaling work. It is neither a coherence threshold nor an established optimum for this architecture. [Hoffmann et al.](https://arxiv.org/abs/2203.15556) · [Muennighoff et al. on repeated data](https://arxiv.org/abs/2305.16264)

## Controlled size comparison

Both dense models used the same 2,010,603 training tokens for three epochs, 1,488 updates, seed 1977, tokenizer, schedule and held-out documents. The 49M model uses 16 layers of width 512, eight query heads, four KV heads and intermediate width 1,408. The models share a data split and hyperparameters but initialization and batch permutation can differ. The retrieval gate was separately recalibrated on the same validation split for each model.

| Held-out canonical bits per byte | 10.2M | 49.3M |
|---|---:|---:|
| Original FAA and Title 14, dense | 1.304 | 1.267 |
| Original with retrieval | 1.179 | 1.160 |
| NASA Glenn engineering articles, dense | 2.015 | 2.005 |

The new transfer set includes 79 pages, 236,977 bytes and 101,698 tokens, drawn from NASA Glenn's [Guide to Aerodynamics](https://www1.grc.nasa.gov/beginners-guide-to-aeronautics/learn-about-aerodynamics/). The collection retained long explanatory paragraphs, removed exact duplicates, excluded three interactive/calculator pages, and logged one HTTP 404. Missing equations, diagrams and short paragraphs limit completeness. The model never trained on these pages. Reserve this sample for transfer testing. See [the manifest](aero_manifest.json).

The 49M dense sample for “An airplane wing produces lift because” drifted into repetitive certification prose using seed 1977 and top-20 sampling. A single example and next-token loss provide limited evidence about coherent explanations. About 82% of the pilot training bytes were regulations. More capacity alone did little for engineering transfer here.

## Original sizing recommendation

The [project roadmap](../../ROADMAP.md) now prioritizes a controlled memory benchmark. The sizing recommendation below remains a candidate for later training.

Target 335M for the first sustained experiment. Build a general-language and explanatory STEM foundation, then specialize on civil aviation engineering. Keep edition-sensitive references in dated retrieval storage. Assess explanatory coherence with held-out prompts, separate factual grading, rubric-based comparisons, and repetition checks. Before a multiday run, add streaming data shards and resumable checkpoints including optimizer, random state and data position. Measure a sustained segment before fixing the schedule.

## Local replay

Use the existing 3.12 environment from Independent-LLM. The 49M model lives in LOCALAPPDATA/LLM-Ax-Civil-Aviation/ax49m-pilot to keep the 197 MB checkpoint outside Git. Run Transformer.generate with AX_TRANSFORMER_OUT set to that folder. The original model is selected in a fresh shell. To train a new 49M comparison use a separate output directory containing copies of the three original corpus files listed in the [pilot guide](README.md), then run Transformer.train --size 49m and Transformer.memory. The transfer check reads the original model from the default output and the new model from the local pilot directory. Run it in a fresh shell after Transformer.aero_data. All retained prose has per-file hashes. The NASA site can change.

```powershell
$python = "$env:LOCALAPPDATA/independent-llm-tokenizer-312/Scripts/python.exe"
& $python -m Transformer.capacity --out "$env:TEMP/ax-capacity-replay.json"
& $python -m Transformer.capacity --large --out "$env:TEMP/ax-large-replay.json"
& $python -m Transformer.transfer
$env:AX_TRANSFORMER_OUT = Join-Path $env:LOCALAPPDATA 'LLM-Ax-Civil-Aviation/ax49m-pilot'
& $python -m Transformer.generate "An airplane wing produces lift because" --dense --tokens 60
```

[Initial probes](capacity.json) · [Large probes](large_probes.json) · [Training](training49m.json) · [Retrieval](retrieval49m.json) · [Transfer](transfer.json)
