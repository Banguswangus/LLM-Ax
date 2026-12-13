# Matched patch boundaries · v2

High-entropy cuts helped slightly at equal byte exposure. **Tied BPE remains the control.** All four patch methods reached their lowest observed mean loss at 1,024 steps and then deteriorated. At that checkpoint the low-entropy rule led the patch models. A single late checkpoint overstates the advantage of high-entropy cuts.

## Results

Each cell is the mean of seeds 913, 914 and 915. Lower is better. The four languages each contribute 16,384 held-out bytes. Language columns and the first mean use 512 updates, exactly 1 MiB of training exposure. The final column uses three seconds of warmed training per run.

| Method | English | Spanish | Chinese | Arabic | Mean at 1 MiB | Mean at 3 s |
|---|---:|---:|---:|---:|---:|---:|
| Tied BPE 4K | 3.2429 | 3.1097 | 3.3305 | 2.0910 | 2.9435 | 3.0065 |
| Fixed 8 | 4.0913 | 3.7259 | 4.6886 | 2.4404 | 3.7366 | 3.7733 |
| High entropy | 4.0877 | 3.7141 | 4.6944 | 2.4291 | 3.7313 | 3.7105 |
| Low entropy | 4.0811 | 3.7241 | 4.7015 | 2.4282 | 3.7337 | 3.7463 |
| Random cut | 4.0947 | 3.7291 | 4.7045 | 2.4477 | 3.7440 | 3.7551 |

The high-entropy rule improved over fixed eight by 0.0049, 0.0052 and 0.0056 bits/byte across seeds at 512 steps, about 0.14% on average. It lost 0.0057 on Chinese in the three-seed mean. The larger timed advantage of 0.0628 includes different update counts and repeated exposure. Randomization matched the high-rule training split distribution in expectation. Its worse performance suggests that position variability alone is insufficient. Three seeds on one sample per language cannot establish a universal effect.

| Updates | Fixed 8 | High | Low | Random |
|---:|---:|---:|---:|---:|
| 128 | 4.4227 | 4.4028 | 4.4387 | 4.4390 |
| 256 | 3.9577 | 3.9392 | 3.9666 | 3.9679 |
| 512 | 3.7366 | 3.7313 | 3.7337 | 3.7440 |
| 768 | 3.6672 | 3.6664 | 3.6604 | 3.6730 |
| 1,024 | 3.6454 | 3.6435 | 3.6347 | 3.6504 |
| 1,536 | 3.6517 | 3.6451 | 3.6420 | 3.6580 |
| 2,048 | 3.6882 | 3.6712 | 3.6771 | 3.6931 |

The curve replay reproduced every 512-step patch mean exactly. These curves were added after seeing the timed results. Treat the checkpoint comparison as exploratory. Future threshold or stopping-rule selection needs a separate development set and a fresh final test.

## Controlled design and provenance

The public Universal Dependencies r2.15 CoNLL-U train and test splits supply natural sentences. Read only the text field, remove test sentences identical to any training sentence in that treebank, join with line feeds, and take the first 131,072 training and 16,384 test bytes per language. Prefix sampling and genre differences limit representativeness. Official split membership and exact duplicate removal are the separation checks. Related text can remain. Byte slicing can divide UTF-8 characters. [English EWT](https://github.com/UniversalDependencies/UD_English-EWT/tree/r2.15) · [Spanish AnCora](https://github.com/UniversalDependencies/UD_Spanish-AnCora/tree/r2.15) · [Chinese GSD](https://github.com/UniversalDependencies/UD_Chinese-GSD/tree/r2.15) · [Arabic PADT](https://github.com/UniversalDependencies/UD_Arabic-PADT/tree/r2.15) · [File hashes, direct URLs and exclusions](Tokenizer/Benchmarks/v2/sources.json)

Each batch has eight windows per language. Reset context every 64 bytes. Shuffle batches with a paired seed each epoch. Use identical patch-model initialization, AdamW at 0.001, eight global calls and 64 local predictions per window. The unchanged 1,216,512-parameter patch decoder sees four bytes of preceding patch history, the previous local byte and the position. All four patch variants use an estimated 1.108 trillion dense training FLOPs at 512 steps. The BPE model uses 3.180 trillion. See [the model code](Tokenizer/Experiments/boundaries.py).

The tied control retains v1's four-token causal MLP and shared input/output matrix. I retrained a 4,096-entry byte BPE on these training windows and used 1,080 intermediate units to reach 1,217,080 parameters, within 0.05% of the byte models. Four left-padding IDs supply initial context. All real targets count. BPE measures the normalized probability of the canonical token path per byte, while patches directly score next bytes. The models have different receptive fields and projection costs. Cross-family scores are descriptive. The clean boundary ablation is within the four patch models.

Timing starts after preprocessing and 20 disposable warm-up steps with fresh model and optimizer state. The timer includes data selection from GPU-resident batches, forward/backward, optimizer and synchronization every eight updates. Evaluation is excluded. Run order rotates. CPU feature construction took 17 ms fixed, 20 ms high and 901 ms for reference Python BPE encoding of 512 KiB in a single pass, excluding fitting and GPU staging. GPU utilization samples and peak allocated memory include evaluation and other resident batches. [Configuration and preprocessing](Tokenizer/Benchmarks/v2/config.json) · [All trial logs](Tokenizer/Benchmarks/v2)

## Boundary mathematics

Let H(x) denote the training bigram entropy of the next byte given previous byte x, defined in the [mathematical specification](Mathematical_Specification.md). Divide each 64-byte window into four blocks of 16 bytes. In each block, choose first patch length j from 6, 7, 8 or 9 at the earliest position where H of the latest observed byte reaches the high threshold. Use j=10 if none fires. For the low rule reverse the inequality. The second length is 16−j. Thus every block has two patches and every pair averages exactly eight bytes. Only interior cuts move. This constraint isolates placement at fixed work and leaves half of the boundaries fixed.

Thresholds minimize the absolute difference between mean first length and eight on the training blocks over 65 candidate quantiles of unique eligible entropy values. The fitted thresholds are 4.909 bits for high and 3.615 for low. With successive predicted entropies 4.1, 5.2, 3.0 and 4.0 the high rule chooses seven bytes and then nine. The low rule chooses eight and eight. The placebo samples j independently from the training histogram of high-rule cuts, using a fixed schedule seed of 12345 across model seeds. Reproducing random boundaries requires the same schedule. Fixed segmentation always chooses eight.

The vectorized cut routine evaluates four candidates in parallel and selects the earliest trigger. Altering the byte to be predicted and all later bytes cannot affect that prediction's inputs. Prefix-invariance tests cover every position and all four schedules. The rule requires linear time in input bytes, a shared 256-value entropy table and a block counter. The current implementation materializes arrays to remove preprocessing variation during GPU training. [Tests](Tokenizer/Tests/test_boundaries.py)

## Replay

From Independent-LLM in PowerShell use a new output directory. Source downloads are cached under LOCALAPPDATA in independent-llm-ud-2.15. Compare the generated sources.json with v2 before interpreting a replay. The dashboard defaults to the recorded v2 folder.

```powershell
$python = "$env:LOCALAPPDATA/independent-llm-tokenizer-312/Scripts/python.exe"
$env:BOUNDARY_OUT = Join-Path $PWD ('Tokenizer/Benchmarks/replays/' + (Get-Date -Format yyyyMMdd-HHmmss))
& $python -m unittest Tokenizer.Tests.test_math Tokenizer.Tests.test_causality Tokenizer.Tests.test_boundaries
& $python -m Tokenizer.Experiments.boundaries
& $python -m Tokenizer.Experiments.boundary_curve
```

The next variable worth isolating is local context. A decoder that sees only one previous byte inside the patch struggles to model longer dependencies. Compare a small causal local sequence decoder with this baseline before investing in a more costly entropy estimator.
