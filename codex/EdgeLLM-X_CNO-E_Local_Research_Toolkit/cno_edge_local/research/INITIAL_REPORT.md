# Initial experiment report

**Evidence class: measured synthetic matrix projections only.**

12 unit tests passed. The synthetic comparison used three seeds, two serialized-size caps, and held-out random activations. The benchmark does not run a tokenizer, transformer, teacher logits, text generation, or 2 GB device.

| Fixture | Byte cap | Variant | Candidate error | SVD error | Candidate/SVD bytes | Gate passes |
|---|---:|---|---:|---:|---:|---:|
| shared_diagonal | 5000 | cno1 | 1.052e-08 | 0.1369 | 4202/4586 | 3/3 |
| shared_diagonal | 5000 | cno2 | 1.568e-14 | 0.1369 | 4426/4586 | 3/3 |
| shared_diagonal | 9000 | cno1 | 1.052e-08 | 1.254e-15 | 4202/8682 | 0/3 |
| shared_diagonal | 9000 | cno2 | 1.568e-14 | 1.254e-15 | 4426/8682 | 3/3 |
| shared_mixed | 5000 | cno1 | 0.3233 | 0.1053 | 4202/4586 | 0/3 |
| shared_mixed | 5000 | cno2 | 0.01486 | 0.1053 | 4426/4586 | 3/3 |
| shared_mixed | 9000 | cno1 | 0.3233 | 1.335e-15 | 4202/8682 | 0/3 |
| shared_mixed | 9000 | cno2 | 0.01486 | 1.335e-15 | 4426/8682 | 0/3 |
| independent_dense | 5000 | cno1 | 0.7869 | 0.7839 | 4202/4586 | 0/3 |
| independent_dense | 5000 | cno2 | 0.9023 | 0.7839 | 4426/4586 | 0/3 |
| independent_dense | 9000 | cno1 | 0.7869 | 0.6131 | 4202/8682 | 0/3 |
| independent_dense | 9000 | cno2 | 0.9023 | 0.6131 | 4426/8682 | 0/3 |

At the 5,000-byte cap, CNO2 passes the predefined component gate on shared-diagonal and shared-mixed fixtures in all seeds. It fails independent-dense matrices. At the 9,000-byte cap, fixed-rank CNO2 loses to the near-exact SVD on the mixed fixture. CNO1 misses the tight gate on the diagonal fixture at 9,000 bytes despite very small error, because the baseline is near exact. Both candidates use less than their caps, partly because fixed experimental ranks are capped. This is a matched-cap comparison, not identical-size or globally optimized Pareto comparison. A synthetic shared fixture is designed to favor shared structure; it is not evidence of redundancy in pretrained LLMs.

Projection timings include Python/runtime overhead and are not language-model throughput. Peak process RSS was 68,224 KiB on the cloud host (cumulative process high watermark, not system-wide memory). No performance/energy claims for a 2 GB laptop. The dense negative control is a stop signal for that family, not a universal rejection of sharing. Next stage requires actual checkpoint data and a real-model harness. No 32B conversion attempted.
