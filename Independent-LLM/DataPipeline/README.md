# LLM Ax Aero · offline corpus v2

From Independent-LLM in PowerShell, using the installed Python 3.12.9 environment with Beautiful Soup 4.14.3 and NumPy 1.26.4.

```powershell
$python = "$env:LOCALAPPDATA/independent-llm-tokenizer-312/Scripts/python.exe"
& $python -m DataPipeline.build
& $python -m DataPipeline.build --verify
& $python -m unittest -v DataPipeline.test_build
```

The builder reads only the local LLM-Ax-Civil-Aviation cache under LOCALAPPDATA. Transformer/runs/aviation-v1/corpus.json pins 2025 Title 14 CFR volumes 1–3 and 36 FAA AIM pages by URL and SHA-256. Transformer/aero_manifest.json pins 79 cleaned NASA Glenn texts by hash, kept outside the model splits. Four entries without a file are skipped. Unlisted files are ignored. Provenance records do not establish reuse permissions for third-party material. Review rights before adding or distributing data.

The output is builds/aero-v2. Open report.html locally. JSONL files preserve document boundaries and trailing newlines. tokens.npz stores one little-endian uint16 array per document for Transformer.train.corpus. Keep checkpoints separate. Candidate outputs are verified before rename. Existing builds must match or the run fails. Use --out with an unused path for independent builds. Missing or changed sources stop the build. This version deliberately requires the original extracted document hashes before further filtering. New sources need a new manifest and split policy.

## Rules and limitations

Transformer/aviation.py extracts section headings and paragraphs from selected CFR parts and prose from AIM, excluding tables and figures. NFC, soft hyphen removal and whitespace folding precede the v1 filter. Keep lines of at least 12 characters with a letter. Deduplicate case-folded whole lines in train, validation, test order, then require 512 bytes per document. Set membership takes expected linear time and space over input characters. For example, “Wing loading” and “WING LOADING” share one key. Preserving v1 can discard useful short equations and favors train on shared text. Keep the raw cache for future equation-aware extraction.

DataPipeline/build.py additionally screens train for replacement characters, controls, residual markup and lines of at least 20 words with at most three distinct case-folded words. These conservative heuristics target extraction failures. rejected.jsonl records only this second pass with v1 line numbers. Neither semantic accuracy nor near-duplicate removal is guaranteed. The byte BPE fits only train. All reconstructed bytes must match the cleaned text.

## Verified 2026-12-12

| Split | Documents | Bytes | 4K tokens |
|---|---:|---:|---:|
| Train | 66 | 5,597,306 | 2,010,603 |
| Validation | 5 | 242,168 | 86,136 |
| Test | 5 | 295,321 | 106,820 |

39,219 input lines, 785 short or nonalphabetic, 4,373 duplicates, zero additional rejections. NASA transfer totals 236,977 bytes. CFR contributes 4,570,013 training bytes (81.65% approximately). Four tests passed including corruption detection and identical rebuild. Transformer.train.corpus loaded all 76 documents. Transformer.audit.overlap found 1,673/85,981 validation and 1,059/106,665 test windows of 32 tokens present in train. At 128 tokens, 39/85,501 validation and 0/106,185 test windows matched. Adjacent windows can count one passage many times. Audit those spans before interpreting validation gains. Keep the original control frozen.

## Morning run

Run `& $python -m DataPipeline.morning` once on December 13. It verifies the saved build, compares a temporary rebuild, fits one training-only BPE merge list, checks the 4K control prefix and measures the four prefixes on validation. The dated JSON is created exclusively. One warm-up precedes five timed passes per size. Timing includes Python encoding only. For V vocabulary entries each ID needs w = ceil(log2 V) bits. A document with n IDs needs ceil(n × w / 8) packed bytes excluding metadata and vocabulary. Three 4K IDs require 36 bits or 5 whole bytes, versus 6 bytes as uint16. Packed size is calculated. The array archive uses ZIP compression separately. More bytes per token can shorten sequences while larger tied embeddings and softmax increase compute. Keep the tied 4K model as control until measured end-to-end results support a change.
