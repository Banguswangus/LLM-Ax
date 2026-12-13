# Tokenizer experiments · v1

[LLM Ax-10M aviation pilot](Transformer/README.md) records the first randomly initialized causal transformer, held-out documents and retrieval comparison.

[V4 GPU memory and matched BPE](Fast_Memory.md) measures compact lookup, whole-patch neural bypass and retrieval parity on a new multilingual slice.

[LLM Ax A+C playback · v3](AC_Playback.md) compares wider byte context, standalone memory, learned mixing and actual neural bypass with tied BPE.

The [v2 follow-up](Patch_Boundaries.md) controls the patch count exactly and repeats the study across four languages and three seeds.

**The tied categorical head learned the most per measured GPU-second on this machine.** The strongest alternative was a normalized two-stage head. It won the single-seed comparison at matched estimated dense arithmetic, then lost all three equal-time trials. The choice of budget changes the engineering decision.

## Predicting the next BPE token

Every head used four previous 32K BPE tokens, a shared 128-wide embedding space and an MLP. Model sizes ranged from 4.85M to 4.93M parameters. In the fixed-step runs all heads saw the same 30,720 targets in the same order for each seed. Scores pool code, prose, multilingual text and math by scored byte count; the tables report means across seeds 913, 914 and 915. Uniform random bytes are a separate distribution-shift control in the logs. Lower bits per byte is better.

| Head | 120-step bits/byte | Exact top-1 | Three-second bits/byte | Measured training steps in three seconds |
|---|---:|---:|---:|---:|
| Tied categorical | 3.005 | 33.84% | **2.458** | 2,852–2,944 |
| Two-stage categorical | 3.147 | 32.99% | 2.750 | 2,040–2,256 |
| Binary, 15 outputs | 3.530 | 27.67% | 3.309 | 2,568–2,864 |
| Hamming, 20 outputs, bitwise loss | 3.468 | 30.71% | 3.365 | 2,628–2,928 |
| Hamming, 20 outputs, conditional likelihood | 3.388 | 31.67% | — | — |

The normalized score codes the canonical token sequence given four initial tokens. It omits framing and alternative segmentations of the same bytes. The two-stage exact top-1 enumerates groups during evaluation. The ECC top-1 uses the most likely valid codeword. The cheap syndrome decoder has different accuracy and latency.

At seed 913, about 894 billion estimated dense training FLOPs bought 120 categorical steps (2.990 bits/byte), 826 two-stage steps (2.839), or 885 binary or ECC steps (3.320 and 3.326). The longer runs see more sampled windows. These FLOPs exclude optimizer updates, normalizers and memory traffic. Dense train FLOPs per fixed-step run were 893.89G for tied and 121.15G for binary, a 7.38× ratio for the complete dense maps. The output widths differ by 2,185×. Neither number predicted elapsed-time speedup. The matched-time trial used warm-up, fresh model and optimizer state, rotated order, batches of 256 and synchronization every four steps. Its three-second interval excludes validation, setup and dataset encoding.

The tied model has 4,851,072 parameters. The 15-logit head has **4,853,007**, because it retains the input embeddings and adds a separate tiny projection. Peak allocated training VRAM was around 252 MiB for tied and 153–159 MiB for binary. Whole-machine sampled used RAM was 13.9–14.4 GiB across timed runs. Mean device-wide GPU utilization across seed averages was 49% for tied and 32% for binary. These measurements include GPU activity from the desktop, and allocator figures exclude driver/context memory. Seed 913 median prompt-to-one-token latency was 0.183 ms tied, 0.267 ms binary and 0.299 ms hard ECC on one short prompt. This includes CPU encoding, host/device transfers and byte rendering. The fixed-step training timings include cold-start effects and should not be used to rank throughput.

## What parity bought

At 5% independent channel flips, intact codeword accuracy was 36.23%, rising to 73.54% after syndrome decoding. The predicted value was 73.58%. Across all 32,768 IDs, every possible single-bit flip was corrected. In neural prediction at seed 913, exact 20-bit matches occurred on 26.83% of text targets. Syndrome correction raised ID accuracy to 28.84%. Soft decoding reached 30.63%. The code-domain per-bit accuracy was 73.26%. Partial bit accuracy is an inadequate substitute for token accuracy.

The [syndrome trellis](Tokenizer/Error_Correction/trellis.py) computes the exact conditional normalizer and best valid ID without materializing the entire vocabulary. Its 20 stages each update 32 syndrome states. Across CPU and GPU checks at batch sizes 1, 32 and 256, its best IDs matched exhaustive search, normalizers agreed within 0.000004 and gradient errors were below 0.000002. At batch 256 the CPU normalizer took 0.480 ms versus 3.855 ms for enumeration. On CUDA the same comparison was 0.605 ms versus 0.155 ms. The eager implementation performs many small serial GPU dispatches. Training the same ECC head on this exact conditional likelihood improved its mean score from 3.468 to 3.388. This gives a reproducible CPU algorithm and an objective-function improvement without a GPU speed claim.

## Standalone encoding

All four BPE vocabularies reached their requested sizes, matched reference token IDs, and reconstructed each of the five validation domains exactly. Results below use the 26,327 held-out code bytes. The wire ratio divides raw by encoded bytes including framing and excluding the shared vocabulary. The rate includes actual ID packing or unpacking. Three passes per transform give only a small-input throughput estimate.

| BPE vocabulary | Bytes/model position | Raw/wire | Encode MB/s | Decode MB/s |
|---|---:|---:|---:|---:|
| 4,096 | 2.46 | 1.637 | 1.02 | 24.79 |
| 8,192 | 2.66 | 1.635 | 0.98 | 26.92 |
| 16,384 | 2.86 | 1.632 | 0.94 | 23.54 |
| 32,768 | 3.00 | 1.599 | 0.97 | 27.21 |

A larger vocabulary shortened sequences while increasing packed wire size in this slice. At 32K the reference library encoded unframed IDs at 2.36 MB/s versus 0.92 MB/s in our Python implementation. Both include the same whitespace chunking, and the reference includes Latin-1 remapping. Its reference decode uses per-token Python API calls. On random binary input, 32K BPE reached 1.03 bytes/position and raw/wire of 0.55.

## Does predictive entropy choose better boundaries?

Each run below used the same random 64-byte training windows, 115,200 raw training bytes, one seed and 1,216,512 parameters. Outputs are normalized byte predictions including the first byte of each window. Global projections run once per patch. The local decoder predicts every byte. The VQ variant uses quantized completed-patch history.

| Context unit | Global positions in training | Estimated dense train GFLOPs | Code BPB | Prose BPB | Multilingual BPB | Math BPB | Random BPB |
|---|---:|---:|---:|---:|---:|---:|---:|
| Raw byte | 115,200 | 815.4 | 4.373 | 4.385 | 7.447 | 6.191 | 11.376 |
| Fixed four | 28,800 | 220.8 | 4.733 | 4.916 | 6.717 | 6.525 | 10.935 |
| Fixed eight | 14,400 | 121.7 | 4.826 | 5.135 | 7.335 | 6.849 | 10.700 |
| Entropy | 14,923 | 125.3 | 4.727 | 4.850 | 8.249 | 6.777 | 11.495 |
| Fixed four with VQ history | 28,800 | 220.8 | 4.871 | 5.132 | 6.875 | 6.817 | 10.883 |

Fixed eight is the closer arithmetic control for the entropy method. Entropy improved code and prose while worsening multilingual text. Its multilingual result even exceeded the 8-bit uniform-byte reference. Numeric byte centroids degraded all four text-domain scores versus fixed four. These are small-data, single-seed effects. Deciding on a patcher requires balanced natural text and equal-time replications.

## Reconstruction and conditional memory

The learned eight-bit autoencoder reconstructed 29.5% of individual code bytes and 6.76% of padded code patches exactly. On random input byte accuracy fell to 1.22%. The lossless VQ escape path reconstructed every domain and expanded held-out code to about 1.18× its original size. The compact latent and the residual needed for losslessness must both be charged to the system.

In the 4,096-byte code prefix test, adding a leading byte yielded trigram-set Jaccard scores of 0.999 for raw bytes, 0.999 for BPE, 0.989 for entropy patches, 0.086 for 12-bit groups and 0.026 for four-byte VQ codes. The VQ probe had 969 distinct keys and 85 excess collisions in 4,096 slots, versus 1,947 keys and 418 excess collisions for bytes. A representation that aliases inputs before hashing can look artificially good on collisions. Raw byte hashing averaged 887 ns per occurrence, versus 26 ns for a precomputed index lookup into a hot one-byte table. This leaves memory bandwidth and trained retrieval benefit open.

## Evidence and next experiment

The first experiment to advance is an equal-time fixed-eight versus entropy comparison with the **same byte decoder and matched mean patch length** on a balanced natural corpus. Retain tied BPE as the reference in the next causal sequence-model study. These local likelihoods measure short-context learning and do not evaluate reasoning or predict a 1B model's intelligence.

[Raw JSON and learned artifacts](Tokenizer/Benchmarks/v1) · [Mathematical specification](Mathematical_Specification.md) · [Reproduction commands](README.md)
