# Tokenizer research backlog

See the [project roadmap](../ROADMAP.md) for current priorities. The original tokenizer proposals below preserve the reasoning behind earlier experiments. Their model-size targets and ordering are historical.

The [matched-budget v2 trial](Patch_Boundaries.md) completed the first fixed-eight comparison below. The next priority is to isolate local decoder context while retaining the tied BPE control. A broader corpus and fresh evaluation split are still needed.

1. **Establish the byte-patching Pareto curve.** Keep the trained byte predictor, fixed-8 and predictive-entropy controls. Train on a balanced, document-separated corpus of natural prose, multiple scripts, mathematics and code. Fit predictive entropy on training only, sweep the threshold to match mean patch length and report held-out byte likelihood against measured GPU time. Match both context bytes and local decoder capacity.
2. **Test the categorical result in sequence modeling.** Use a randomly initialized small causal transformer with tied embeddings. Compare 4K, 8K and 32K BPE at equal raw-byte exposure and elapsed time, include prompt encoding and autoregressive decoding. Count active and total parameters and measure attention at equal byte context. The four-token MLP bypasses these effects.
3. **Keep two-stage prediction as a resource-specific candidate.** Its normalized likelihood is inexpensive on paper and its equal-arithmetic result merits a larger-batch or memory-constrained replication. Use several seeds and a separately held-out test set after selecting hyperparameters.
4. **Treat the Hamming trellis as a correctness oracle.** An implementation with fused transitions would need to beat both dense enumeration and the categorical model on the target workload before larger ECC runs.
5. **Evaluate n-gram utility before allocating memory.** Vary table size and hash count, measure frequency-weighted interference, semantic aliases and retrieval benefit under equal memory. Compare fixed patch alignment with byte-anchored keys. Scale toward 50M only after a repeatable quality advantage per GPU-second survives controls.
