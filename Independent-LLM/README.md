# LLM Ax

Tokenizer research and experiments for LLM Ax.

[V2 matched patch boundaries](Patch_Boundaries.md) compares tied BPE with four byte models on balanced natural text and includes replay commands.

[Results](Experiment_Results.md) · [Mathematics and worked examples](Mathematical_Specification.md) · [Literature and provenance](Research_Journal.md) · [Design decisions](Design_Decisions.md) · [Roadmap](Master_Roadmap.md)

## Local dashboard

From this directory in PowerShell, run the following command if the dashboard is stopped. Open [the local dashboard](http://127.0.0.1:8765/). The viewer binds only to loopback and requires neither an account nor a build.

```powershell
$labPython = "$env:LOCALAPPDATA/independent-llm-tokenizer-312/Scripts/python.exe"
& $labPython -m Tokenizer.Dashboard.server
```

## Reproduce the experiments

The recorded environment uses Windows, CPython 3.12.9, torch 2.7.1+cu128, NumPy 1.26.4, tokenizers 0.22.1 and psutil 7.1.3. A clean environment on another compatible Windows machine can install the PyTorch wheel from its official cu128 index and the other three pinned libraries from PyPI. For exact corpus reproduction compare the normalized source hashes with [corpus.json](Tokenizer/Benchmarks/v1/corpus.json). The training corpus depends on the standard library installation.

```powershell
$labPython = "$env:LOCALAPPDATA/independent-llm-tokenizer-312/Scripts/python.exe"
& $labPython -m unittest -v Tokenizer.Tests.test_math Tokenizer.Tests.test_causality
$env:TOKENIZER_RUN_DIR = Join-Path $PWD ('Tokenizer/Benchmarks/replays/' + (Get-Date -Format yyyyMMdd-HHmmss))
$env:OPENBLAS_NUM_THREADS = '1'
$modules = @('Experiments.fit','Benchmarks.standalone','Binary_Encoding.wire','Experiments.heads','Experiments.factored','Experiments.timed_heads','Experiments.trellis_bench','Quantized_Latents.binary_autoencoder','Experiments.patch_lm')
foreach ($module in $modules) {
    & $labPython -m "Tokenizer.$module"
    if ($LASTEXITCODE) { throw "Experiment failed in $module" }
}
```

Run modules from the project root. The replay directory keeps the original v1 snapshot intact. Remove the session variable or start a fresh shell to return the dashboard to v1. Source settings pin seeds, dimensions, batch sizes and stopping criteria. GPU timing, floating-point behavior and system usage vary across runs. The artifact bundle contains aggregated metrics and intermediate loss curves. Neural LM checkpoints are regenerated from seeds, while the trained binary autoencoder is saved.
