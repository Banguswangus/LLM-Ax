# Design decisions

| Choice | Reason | Consequence |
|---|---|---|
| Byte alphabet, reversible whitespace chunks | Exact recovery is testable for every byte value | Segmentation depends on whitespace and can burden some languages |
| One 32K training run with frozen merge prefixes | Every BPE vocabulary comparison shares its training history | Vocabulary size also changes fixed-width storage cost |
| Four-token MLP for head comparisons | Shared trainable backbone and paired random draws isolate the head | The result measures local prediction on a small corpus |
| Tied categorical reference | Input/output weights can be shared in a realistic baseline | Parameter savings from a narrow output projection become very small |
| Distinct matched-step, matched-arithmetic and matched-time results | Budget choice changes which method wins | Dense FLOPs omit memory traffic and optimizer work |
| Causal entropy and measured lossless escape path | Prevent lookahead and preserve arbitrary inputs | Learned centers alone lose information |
| Probe hashes using bytes, token IDs and discrete latents | Inform memory design before committing millions of parameters | Toy CPU lookup does not predict offloaded embedding latency |
| No model weights imported | Test the user's independently trained representation | No quality claims for a large pretrained LLM |

The BPE vocabulary is shared research infrastructure. A production tokenizer, n-gram implementation, attention pattern and MoE routing policy remain open decisions.
