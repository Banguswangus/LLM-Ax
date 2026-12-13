# LLM Ax · GPU retrieval, complete patches and matched BPE · v4

**Keep the learned blend and the tied BPE retrieval control.** A small byte-model advantage survived the stronger control on this dataset. Whole-patch replacement cost more time than it saved. All results below use the local RTX 5090 with PyTorch 2.7.1+cu128.

## Equal access to memory

Each model received the same 512 KiB of training text, two passes in paired batches, the same 16 KiB of separate gate calibration text, and a training-only count index. Every head used the same four gate inputs, zero initialization, 200 Adam updates and interpolation rule described in [v3](AC_Playback.md). For each language the new evaluation slice starts immediately after the first line feed at or after byte 16,384 of the filtered test split. It includes 16,384 bytes per language and excludes the previous slice. The previous slice is reported separately as a replay. [Source URLs and hashes](Tokenizer/Benchmarks/v2/sources.json) · [New slice hashes](Tokenizer/Benchmarks/v4/timings.json)

Means across English, Spanish, Chinese and Arabic and seeds 913–915. Lower bits per byte is better. Index sizes are persistent array payloads and exclude temporary outputs and allocator overhead.

| Model and retrieval limit | Index MiB | Neural alone | Memory alone | Learned blend, new slice | Blend, replay |
|---|---:|---:|---:|---:|---:|
| Byte, eight previous bytes | 37.39 | 3.3783 | 3.4247 | 2.7508 | 2.5807 |
| Tied 4K BPE, eight previous tokens | 32.18 | 3.0697 | 3.2670 | 2.7799 | 2.6204 |
| Tied 4K BPE, whole tokens within eight previous bytes | 32.18 | 3.0697 | 3.2200 | 2.7804 | 2.6263 |
| Byte, seven previous bytes, exploratory | 29.43 | 3.3783 | 3.3477 | 2.7434 | 2.5732 |

The primary comparison gives bytes a 0.0291 bits/byte advantage, approximately 1.05%. All three seeds favor bytes. BPE retrieval removes most of the old gap. The seven-byte run was added after seeing the first comparison to test a smaller storage budget. Its improvement needs independent replication.

| New slice | Eight-byte blend | Eight-token BPE blend |
|---|---:|---:|
| English | 3.0181 | 3.0108 |
| Spanish | 2.6188 | 2.6864 |
| Chinese | 3.1606 | 3.0949 |
| Arabic | 2.2057 | 2.3277 |

The byte architecture wins two languages. A universal architectural advantage remains unproven. Tied BPE scores its canonical token path, while byte prediction directly scores bytes. The networks have different receptive fields, about 1.217M versus 1.254M parameters, and different dense operations. The count lookup cap constrains only retrieved history. The BPE tokenizer and neural context still use tokens. The span control adds the lengths of preceding tokens from newest to oldest until the next one would exceed eight bytes. For preceding token lengths 3, 4 and 2, only the first two fit. All models use 64-byte resets. See [paired experiments](Tokenizer/Experiments/matched_memory.py).

## Compact lookup and GPU residency

The original Python byte lookup took 136.05 ms per 16 KiB on average in the interleaved comparison. Compact NumPy took 100.41 ms. The resident CUDA kernel took 0.138 ms in that trial. On all fresh byte slices, the maximum absolute probability error against the original Python lookup was below 0.0000002. GPU and compact CPU results also agreed within 0.000002 for all BPE slices, with exact context lengths and counts. All byte and BPE rows passed normalization checks. The v3 Python index used roughly 340 MiB incremental process memory. The comparable v4 byte arrays occupy 37.39 MiB per resident copy. Construction still uses temporary host arrays.

The initial BPE timings fluctuated substantially with CPU work between calls. A separate continuous benchmark used 15 warmups and 21 synchronized calls per case. Entries are means of the four per-language medians in milliseconds. The last column includes transfer of prepared symbol and offset arrays to CUDA and computation of gate features.

| Input | Resident lookup | With features | Transfer and features |
|---|---:|---:|---:|
| 64 raw bytes | 0.040 | 0.144 | 0.187 |
| 16 KiB raw bytes | 0.121 | 0.187 | 0.232 |
| 64 bytes via BPE | 0.031 | 0.146 | 0.191 |
| 16 KiB via BPE | 0.125 | 0.692 | 0.712 |

The 16 KiB rows score many known prefixes concurrently. Autoregressive generation has different dependencies. Tokenization, model inference and index construction are excluded from this lookup table. Separate batched blended scoring including lookup and neural inference averaged 0.823 ms for eight-byte context and 1.222 ms for BPE on prepared GPU inputs. The Python harness prepares neural and lookup inputs separately, including duplicate tokenization for BPE. Its preparation timings are recorded separately. [Timing harness](Tokenizer/Experiments/fast_memory.py) · [Continuous benchmark](Tokenizer/Experiments/resident_latency.py) · [Raw measurements](Tokenizer/Benchmarks/v4)

### How the index works

The reverse trie reads history newest first. Node zero is the empty context. With alphabet size V, parent node u and next older symbol b, the child key is uV+b. For V=256, u=3 and b=5 the key is 773. Multiplication and addition are reversible by division and remainder. This avoids packing eight 12-bit BPE symbols into a 64-bit integer. A 64-bit mixer spreads keys over a power-of-two table. Linear probing advances one bucket at a time until either the full key matches or an empty bucket ends the search. The key comparison prevents hash collisions from producing false hits. The byte table contains 1,102,294 nodes and 2,097,152 slots. Its longest insertion took 51 probes.

An offset array delimits each node's observed continuations. For count c, total N and D distinct continuations, store weight c/(N+D) and backoff D/(N+D). Starting from the longest hit, add observed weights times the current scale, multiply the scale by the backoff, and continue to the parent. Distribute remaining mass uniformly. For a parent probability 0.1, c=7, N=10 and D=2 the child contributes 7/12 plus 2/12 times 0.1, giving 0.6. This equals the original interpolation. Expected lookup work per row is proportional to depth plus visited edges plus V for dense output. Worst-case probing grows with table size. Storage is linear in nodes, slots and observed edges. The CUDA block shares one probability row across threads. Dense BPE output and entropy reduction remain more expensive than byte output. [Compact arrays](Tokenizer/Ngram_Compatibility/compact.py) · [CUDA kernel](Tokenizer/Ngram_Compatibility/lookup.cu) · [Windows NVRTC bridge](Tokenizer/Ngram_Compatibility/gpu.py)

## Complete eight-byte retrieval

For every matched suffix the training index stores the start of the most frequent next eight-byte string, its count and the total number of eligible training occurrences. Training uses every offset with eight available bytes inside a reset window. The extra resident table and source bytes cost 13.11 MiB. At each aligned patch start the route sees only earlier bytes. If the count and modal fraction pass the thresholds, the implementation removes that patch from both the global MLP and all eight local neural predictions. The remaining patches are compacted and remapped. No lookahead or target-match decision is used. [Complete-patch index and compaction](Tokenizer/Ngram_Compatibility/whole_patch.py)

A retrieved string alone assigns zero probability to every alternative. For scoring, give half the probability mass to that string and half to the normalized product of the eight causal memory distributions. For a candidate with memory probability 0.02 the assigned probability is 0.51. Another string with memory probability 0.02 gets 0.01. The product uses the actual preceding bytes for each conditional during teacher-forced scoring. The joint distribution sums to one. An incorrect proposal still has a finite code length. Neural fallback uses the learned blend. This is a prediction experiment, with no guarantee that emitting the modal patch would reproduce an input exactly.

| Minimum count / share | Skipped out of 8,192 | Exact proposals | Bits/byte | ms per 16 KiB |
|---|---:|---:|---:|---:|
| Dense blend | 0 | — | 2.7508 | 0.823 |
| 1 / any | 7,923 | 95 | 3.5178 | 1.720 |
| 2 / 50% | 294 | 25 | 2.7816 | 1.803 |
| 3 / 80% | 28 | 5 | 2.7538 | 1.586 |

Counts are unique decisions on the fresh slice. The training-only proposals are identical across model seeds. The strict rule had 28 correct out of 45 on the old slice, then only 5 of 28 on the new one. The difference cautions against choosing thresholds on the original test set. Sparse routing adds GPU synchronization, row selection, and joint scoring. The fallback still computes the byte memory distribution. Eliminating neural operations did not reduce measured wall time here.

## Replay

From Independent-LLM use the existing Windows Python 3.12 environment and bundled CUDA 12.8 NVRTC. The compiled kernel loads in process. No additional packages or system settings are required on the tested machine.

```powershell
$python = "$env:LOCALAPPDATA/independent-llm-tokenizer-312/Scripts/python.exe"
$env:AX_FAST_OUT = Join-Path $PWD ('Tokenizer/Benchmarks/replays/' + (Get-Date -Format yyyyMMdd-HHmmss))
& $python -m unittest Tokenizer.Tests.test_math Tokenizer.Tests.test_causality Tokenizer.Tests.test_boundaries Tokenizer.Tests.test_retrieval Tokenizer.Tests.test_fast_memory
& $python -m Tokenizer.Experiments.fast_memory
& $python -m Tokenizer.Experiments.resident_latency
& $python -m Tokenizer.Experiments.matched_memory
```

The tests verify collision resolution, fallback, CPU versus GPU probabilities, BPE span limits, complete candidate counts against brute-force counting, future-byte invariance and remapping of skipped rows. [Tests](Tokenizer/Tests/test_fast_memory.py)
