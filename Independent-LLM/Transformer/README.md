# LLM Ax-10M · Aviation pilot

The first dense model trained locally from random weights. Its 10,163,840 parameters include a tied vocabulary matrix. On five unseen documents, adding GPU-resident n-gram retrieval reduced canonical-sequence bits per byte by 9.60%. A generated weather-related completion drifted into unrelated regulatory language within 40 tokens. This checkpoint is useful for next-token experiments. Generated guidance is unreliable.

## Source selection

I chose structured civil aviation prose for the first bounded run because both sources have machine-readable document boundaries. The material covers a specific edition and omits tables, illustrations and some nested lists. The encoded text is a research snapshot, unsuitable as a complete or current reference. GovInfo describes the general federal-work rule and exceptions for third-party material. The source manifest records exact URLs and SHA-256 digests. The cached sources and encoded data are for local experiments. [GovInfo policy](https://www.govinfo.gov/about/policies) · [Manifest](runs/aviation-v1/corpus.json)

- **Civil aviation terminology and regulatory language** supplied this run. The FAA Aeronautical Information Manual contributed selected sections from chapters 1–8. Selected parts of the 2025 annual Title 14 volumes 1–3 supplied 81.6% of training bytes. The pilot omits changes outside that snapshot. [FAA AIM](https://www.faa.gov/air_traffic/publications/atpubs/aim_html/) · [GPO bulk XML](https://www.govinfo.gov/bulkdata/CFR/2025/title-14)
- **Aviation weather and human factors** would add explanatory material about weather systems, visibility and decision-making. Weather for Aircrews is a public historical military aviation source dated 2012. Keep edition-sensitive material in a dated retrieval collection. [Air Force Weather for Aircrews](https://static.e-publishing.af.mil/production/1/af_a3_5/publication/afh11-203v1/afh11-203v1.pdf) · [NOAA JetStream](https://www.noaa.gov/jetstream) · [FAA handbooks](https://www.faa.gov/regulations_policies/handbooks_manuals/aviation)
- **Civil accident analysis** could teach distinctions among observed facts, contributing conditions and findings. Separate records by investigation ID and reserve later years for evaluation. [NTSB downloadable datasets](https://www.ntsb.gov/safety/data/Pages/Data_Stats.aspx)
- **Aerodynamics and flight physics** would add worked explanations, units and mathematical relationships. Start with NASA Glenn educational resources, then select reports individually for source rights, clean text and usable equations. [NASA Glenn](https://www1.grc.nasa.gov/beginners-guide-to-aeronautics/) · [NASA Technical Reports Server](https://ntrs.nasa.gov/)

The last three paths are candidates for later data expansion. No external model weights were imported. Public access alone does not resolve rights to all embedded material.

## Data audit

The downloader uses the official bulk XML endpoint. The initial GovInfo content URLs returned HTML despite a successful HTTP response. XML parsing and source hashes are used in the actual pipeline. Text is NFC-normalized, soft hyphens removed, whitespace collapsed, and short or nonalphabetic blocks omitted. Case-insensitive exact block deduplication visits training first and removed 4,373 duplicates. This favors unique evaluation passages and removes some legitimate repeated clauses. Whole parts and manual sections define documents. BPE training uses training documents only. All 76 byte round trips and stored document hashes verified.

| Split | Documents | Bytes | BPE tokens | Role |
|---|---:|---:|---:|---|
| Train | 66 | 5,597,306 | 2,010,603 | Weights, merges, memory |
| Validation | 5 | 242,168 | 86,136 | Checkpoint selection and gate calibration |
| Test | 5 | 295,321 | 106,820 | Final scoring |

Validation holds out parts 23, 65 and 139 and AIM sections 2-1 and 7-3. Test holds out parts 33, 141 and 145 and AIM sections 7-2 and 8-1. Exact sliding token comparisons found 1,059 of 106,665 test spans of length 32 in training, and zero of 106,185 spans of length 128. Validation had 39 matching 128-token spans. Similar phrasing and cross-references can persist. [Overlap results](runs/aviation-v1/overlap.json) · [Extraction code](aviation.py)

## Phase 1 · Dense training

Eight pre-normalized residual blocks use width 320, eight query heads, four key/value heads, 40 channels per head, rotary positions and a SwiGLU intermediate width of 832. Each 512-token window starts with a learned context-only ID 4096. Targets range from 0 through 4095. The model sees only earlier tokens. Tail padding is masked in the objective. A single seed of 1977, BF16 autocast, fused AdamW, batch eight, gradient clipping at one and a 75-step warmup with cosine decay gave 1,488 optimizer updates, 6,031,809 real token exposures. Validation BPB went from 4.464 at initialization to 1.552, 1.342 and 1.274. Epoch three won. Summed training intervals were 36.70 seconds excluding evaluation, data and checkpoint writes. Peak allocated GPU memory was 1.385 GiB. Device-wide utilization averaged 63% over samples including validation. Sampled peak system usage was 16.92 GiB. [Training curves and environment](runs/aviation-v1/training.json) · [Weights](runs/aviation-v1/best.pt)

## Phase 2 · Frozen model plus retrieval

A training-only reverse trie with 4,982,476 contexts and 163.7 MiB of persistent arrays uses up to eight previous BPE IDs. The same 512-token resets apply to training counts and queries. The five-parameter sigmoid gate learns from validation predictions for 200 Adam updates. It weights the two normalized distributions using memory entropy, largest probability, log support and matched length. The base checkpoint stays frozen. This experiment measures interpolation after pretraining. Retrieval during neural pretraining and semantic document QA remain separate experiments.

| Held-out document | Dense BPB | Blend BPB |
|---|---:|---:|
| AIM 7-2 | 1.695 | 1.530 |
| AIM 8-1 | 1.917 | 1.733 |
| Part 141 | 1.088 | 0.971 |
| Part 145 | 1.104 | 0.969 |
| Part 33 | 1.302 | 1.191 |
| All scored bytes | 1.304 | 1.179 |

Memory alone scored 1.642 and equal mixing scored 1.196. The learned gate assigned memory 48.4% mean weight. Top-1 rose from 56.01% to 59.05%. On the same 4,096 prepared tokens, warmed batch scoring took 8.61 ms dense and 9.37 ms with retrieval, including probability computation. This is a short teacher-forced timing, excluding index construction and tokenization. It cannot predict single-stream generation speed. [Per-document results](runs/aviation-v1/retrieval.json)

## How the model works

For input vector x of width d, RMSNorm multiplies each coordinate by a learned scale after dividing by sqrt(mean(x²)+ε), with ε=0.00001. For [3,4] the divisor is approximately 3.536. This stabilizes magnitudes before each block. A linear map creates queries Q, keys K and values V. Rotary position encoding rotates each pair (a,b) by angle θ into (a cos θ − b sin θ, a sin θ + b cos θ). A quarter turn takes (1,0) to (0,1). The angle is position times a channel-specific frequency. Relative phases let the network compare different positions. Two query heads share one key/value head to reduce key/value storage.

Causal attention is softmax(QKᵀ / sqrt(h) + M)V where h=40 is the head width, the superscript T denotes transpose, and M is zero for allowed positions and negative infinity for future positions. Softmax exponentiates scores and divides by their sum. Two equal allowed scores average the two values. A residual connection adds the projected result to x. The next branch computes a pair of projections g and v, then multiplies SiLU(g)=g/(1+exp(−g)) elementwise by v before projecting back. For g=0, its contribution is zero. This provides a learned gate for feature selection. At sequence length T and feedforward width f, attention costs O(T²d), dense block projections O(Td²+Tdf), and the final shared vocabulary projection O(TdVₛ) for Vₛ entries. Weight tying reuses input embeddings. [Model](model.py)

The loss is the mean negative natural logarithm of the correct next-token probability across real targets. A prediction with probability 0.25 costs two bits. Sum these costs and divide by original byte count to get canonical BPB. The gate uses w times the memory distribution plus (1−w) times the neural distribution. If w=0.4, memory assigns 0.8 and the neural model assigns 0.3, the result is 0.5. See [retrieval mathematics](../Fast_Memory.md) and [phase two](memory.py).

## Run locally

From Independent-LLM in PowerShell, using the existing Windows environment with PyTorch 2.7.1+cu128, NumPy 1.26.4, Beautiful Soup 4.14.3 and psutil 7.1.3, run a short sample. The default builds the count index in RAM from the frozen tokens. The dense flag disables it. Sampling uses the 20 highest probabilities and recomputes context each step.

```powershell
$python = "$env:LOCALAPPDATA/independent-llm-tokenizer-312/Scripts/python.exe"
& $python -m Transformer.generate "The weather report" --tokens 40
& $python -m Transformer.generate "The weather report" --tokens 40 --dense
& $python -m unittest Transformer.test_model
```

For a separate replay, use a fresh output directory. The local raw cache is under LOCALAPPDATA/LLM-Ax-Civil-Aviation. The FAA web edition can change. Compare source hashes before comparing new runs. For an exact training replay using the stored token snapshot, copy corpus.json, merges.json and tokens.npz into the new output directory and skip the acquisition module.

```powershell
$env:AX_TRANSFORMER_OUT = Join-Path $PWD ('Transformer/replays/' + (Get-Date -Format yyyyMMdd-HHmmss))
foreach ($module in 'aviation','audit','train','memory') {
    & $python -m "Transformer.$module"
    if ($LASTEXITCODE) { throw "Run failed in $module" }
}
```
