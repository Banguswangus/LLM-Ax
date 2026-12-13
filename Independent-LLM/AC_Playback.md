# LLM Ax · Retrieval and local decoding · v3

The learned mixture scored **2.581 bits per byte**, compared with **3.293** for the same neural predictor alone. It used both predictors for every byte. Hard routing avoided 26.11% of byte predictions but only 0.17% of global patch evaluations. With this Python index both retrieval paths were slower than neural scoring alone.

## Paired playback

Each neural model received two passes over the same 512 KiB v2 training slice, 512 updates of 32 windows, AdamW at 0.001 and seeds 913–915. Each 64-byte window resets context. Held-out data contain 16 KiB per language. Lower is better. All results are means across seeds except the deterministic memory. The BPE column of comparison uses the canonical token path per byte. The byte models normalize directly over next bytes. Training budgets differ in dense operations and the gate has an additional calibration set.

| System | English | Spanish | Chinese | Arabic | Mean |
|---|---:|---:|---:|---:|---:|
| Ax-00 tied 4K BPE | 3.243 | 3.110 | 3.331 | 2.091 | 2.944 |
| Ax-01 original fixed-eight | 4.091 | 3.726 | 4.689 | 2.440 | 3.737 |
| Ax-02 eight-byte history | 3.733 | 3.378 | 3.941 | 2.120 | 3.293 |
| Ax-03 count memory | 3.398 | 3.216 | 3.640 | 2.243 | 3.124 |
| Ax-04 learned blend | 2.833 | 2.637 | 3.081 | 1.772 | **2.581** |
| Ax-05 entropy fallback | 3.389 | 3.120 | 3.654 | 2.095 | 3.064 |

Ax-00 and Ax-01 reproduce the earlier controls. Ax-02 increases parameters from 1,216,512 to 1,253,648. Its improvement combines increased context and added model capacity. Ax-04 and Ax-05 use that same fitted decoder. The three learned mixture means were 2.578, 2.579 and 2.585. A 50/50 blend scored 2.639 without gate calibration. Pairing the neural predictor with retrieval from the preceding window at the same offset instead gave 3.982. The mismatched control uses a uniform first window and never reads ahead. All twelve neural scores in this control replay exactly reproduced Ax-02.

The 0.654 bits/byte gain from adding correctly aligned memory at fixed weight was much larger than the additional 0.058 from learning the gate. This is evidence for useful complementary predictions in this small corpus. The comparison does not establish a general advantage over BPE, since tied BPE has no matching retrieval branch. The sample has already been examined in v2. It measures local predictability and gives no estimate of personalized technical QA quality.

## What was computed

**Wider context.** For each position, left-pad the previous eight bytes with boundary ID 256. The position after ABC sees five pads and ABC. Look up eight 16-dimensional vectors, concatenate them, then apply two 128-wide dense layers with GELU between them. Add this branch to the original pre-normalization state. The added dense cost per byte is 2 × 128² multiply-adds. Crossing a patch boundary is permitted inside a 64-byte window. [Decoder, training and scoring](Tokenizer/Experiments/playback.py)

**Memory.** Count following bytes for every suffix from length zero to eight, resetting each window. For a suffix s, let N be its total count, D its distinct next bytes, c the count of candidate b and q the probability of b under the next shorter suffix. Predict P(b|s) = (c + Dq)/(N+D). Missing contexts fall back to shorter ones. The empty context backs off to uniform 1/256. If N=10, D=2, c=7 and q=0.1, the result is 7.2/12 = 0.6. Summing over candidates gives one because counts sum to N and q sums to one. This interpolation avoids impossible unseen bytes. A bounded eight-byte suffix means at most nine table updates per byte. Python key slicing and hashing additionally cost time proportional to key length. Each cached distribution needs 256 float32 values. [Count index and standalone benchmark](Tokenizer/Experiments/retrieval.py)

**Combination.** The gate consumes memory entropy in bits, maximum probability, ln(1+N) and matched length divided by eight. A linear combination plus bias passed through sigmoid gives memory weight w. Final probability is w times memory probability plus (1−w) times neural probability. For w=0.75 and component probabilities 0.6 and 0.2, the result is 0.5. Fit the five gate parameters for 200 Adam updates at 0.05 on the next 4,096 training bytes per language, starting after the crossing sentence. Both predictors are frozen. Gate fitting uses target probabilities only during calibration. At evaluation, the gate sees only prefix-derived statistics. Ax-04 evaluates both branches and mixes 256 probabilities per position. [Ablation replay](Tokenizer/Experiments/retrieval_controls.py)

**Bypass.** Ax-05 uses memory alone when entropy is at most 0.5 bits and the neural model alone otherwise. A patch is skipped only if every byte bypasses the neural model. Even a patch with seven bypasses still requires the full global computation for its eighth byte. The implementation selects fallback rows and remaps their patch indices before neural scoring. Sparse selection and copying impose costs. [Causality, probability and sparse-routing tests](Tokenizer/Tests/test_retrieval.py)

## Runtime and memory

The reusable in-process count index required 1,102,294 contexts, about 340 MiB incremental working set and 1.98 seconds to construct. The initial implementation rebuilds it from pinned training text on launch. It has no user document ingestion. Ax-03 averaged 151.7 ms per 16 KiB for CPU lookup and dense distribution construction. The following phase means are milliseconds per 16 KiB, measured with available target prefixes and batched execution on the RTX 5090. Preparation includes input conversion and staging. Lookup includes confidence features and transfer for hybrid rows. Forward times are medians of four warmed measurements averaged over languages and seeds. The phase sums approximate the scoring pipeline. These measurements exclude training and do not measure sequential generation.

| Path | Prepare | Lookup | Routing | Forward |
|---|---:|---:|---:|---:|
| Ax-00 | 27.37 | 0 | 0 | 1.11 |
| Ax-01 | 1.14 | 0 | 0 | 1.63 |
| Ax-02 | 2.54 | 0 | 0 | 2.04 |
| Ax-04 | 2.54 | 164.47 | 0 | 2.04 |
| Ax-05 | 2.54 | 164.47 | 1.62 | 2.35 |

The current bottleneck is building and moving full probability vectors in Python. The next performance test should represent counts sparsely and measure a compiled batched lookup. For a fair quality comparison, give tied BPE a token-level memory control and reserve a new test slice. Keep the 50/50 mixture as the simple reference.

## Reproduction

Use the [v2 corpus and source manifest](Tokenizer/Benchmarks/v2/sources.json) and its frozen tokenizer. No user files were indexed. The memory log contains calibration hashes. The replay checks original slice hashes, uses the v2 batch permutation and records per-language metrics, loss samples, seeds and gate parameters. [Raw v3 logs](Tokenizer/Benchmarks/v3)

From Independent-LLM in PowerShell run

```powershell
$python = "$env:LOCALAPPDATA/independent-llm-tokenizer-312/Scripts/python.exe"
$env:AX_OUTPUT = Join-Path $PWD ('Tokenizer/Benchmarks/replays/' + (Get-Date -Format yyyyMMdd-HHmmss))
& $python -m unittest Tokenizer.Tests.test_math Tokenizer.Tests.test_causality Tokenizer.Tests.test_boundaries Tokenizer.Tests.test_retrieval
& $python -m Tokenizer.Experiments.retrieval
& $python -m Tokenizer.Experiments.playback
& $python -m Tokenizer.Experiments.retrieval_controls
```
