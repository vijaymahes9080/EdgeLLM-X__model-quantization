# NPC research specification and evidence ledger
## Audit and closest prior art
The sibling CNO toolkit contains the earlier public audit. Its observed HEAD was afbb796acc11c9941aa686a01f2bd95945b75dda, 33 commits; current HEAD and full history could not be refreshed through Git because HTTPS certificate verification failed. EXP-6 is synthetic streaming, not real 32B generation. CNO shared bases/dictionaries are prior work, not NPC's contribution. Do not repeat the earlier CNO experiment under a new name. Review all local Git history and AxiomWeave submodule before merging; local Windows drive unavailable in cloud.

Primary sources:
- Fastfood (https://arxiv.org/abs/1408.3060): structured randomized transforms, not general pretrained conversion.
- ACDC (https://arxiv.org/abs/1511.05946): alternating diagonal and fixed cosine transforms; learned structured layers.
- Butterfly (https://arxiv.org/abs/1903.05895; https://github.com/HazyResearch/butterfly): learned fast transform factorizations with sparse stages.
- Monarch (https://arxiv.org/abs/2204.00595): permuted block-diagonal products, structured training and adaptation; baseline.
- HyperNetworks (https://arxiv.org/abs/1609.09106): weight generation, not direct compact execution unless generator output is structured.
- Kaleidoscope (https://arxiv.org/abs/2012.14966): general learnable structured transforms. Published translation example 39M to 30M parameters, 3.6 to 4.9 CPU sentences/s, BLEU 35.2 to 34.2; not 32B inference.
- ProcrustesGPT (https://arxiv.org/abs/2506.02818; https://aclanthology.org/2025.findings-acl.1381/; https://github.com/GrishKate/ProcrustesGPT): closest pretrained structured conversion. Published Llama2-7B PPL 5.47 dense vs 6.54 Kron at 15.04% total parameter removal; OPT125M 27.65 vs 36.08, OPT2.7B 12.47 vs 13.95, OPT13B 10.13 vs 10.67, Llama2-13B 4.88 vs 5.71. Conversion reported V100 32GB or A100 80GB. These are published, not reproduced measurements. Review orthogonal transforms and compare at exactly matched budgets before novelty claims.
- Hardware-aware search related work: https://arxiv.org/abs/2410.02117; KnGPT2 https://arxiv.org/abs/2110.08152. Need direct replication and full systematic literature search before claiming novelty.

Hypothesis: heterogeneous operator graphs selected projection-by-projection with calibration, measured byte/latency/workspace budgets can beat a fixed graph class. This prototype searches a bounded menu and calibrates scaling; it does not implement unrestricted graph search, native codegen or global compiler optimization. Same graph can emerge from existing methods; no verified novelty.

## Mathematical specification
Let x be n by B, W be m by n. ADD sums branch outputs, SEQ applies operators right to left. Counts for a single vector, FP32 bytes = 4 per coefficient, excluding metadata:
| operator | coefficients | work |
|---|---:|---:|
| diagonal n | n | n multiplications |
| permutation n | n integer indices | n gathers |
| block g blocks a by b | gab | gab MAC |
| butterfly stage n/2 pairs | 2n | 2n MAC |
| full log2(n) stages | 2n log2(n) | same MAC |
| A (a by c) kron B (b by d) | ac+bd | acd+abd MAC |
| independent SVD rank r | r(m+n) | r(m+n) MAC |
| Monarch square n=gb | gb²+bg² | same MAC + n gathers |

Kronecker direct row-major reshape x into c by d, then A X B^T; intermediate a by d. Rectangular factors supported. Kron fit uses SVD of rearranged W of shape (ac,bd), truncate rank r; minimizes Frobenius norm for that fixed split, not activation error. Monarch W indexed by output (j,h), input (k,i); each fixed (j,k) submatrix rank one, fitted via SVD. Fixed butterfly blocks have limited topology; arbitrary channel permutation is discrete. Each product rank <= min constituent ranks; ADD rank <= sum of branch ranks, but rank alone does not measure expressivity (a diagonal may be full rank). A smooth polynomial parameterization with p<mn has image measure zero in R^(mn); finitely many discrete choices do not make generic exact representation possible. At fixed precision independent information cannot generally be recovered from fewer bits. Quantization, fitting and distillation change the operator; exact equivalence only under proved identities or verified exact special structure.

Minimize E=|| (W-P) X ||_F / max(||WX||_F, eps) on calibration; selection split chooses candidates; test split never used for selection. E² numerator = trace((W-P)XX^T(W-P)^T). Reference fits weight SVD then optionally alternates input/output scale least squares; clipped scale [-8,8] prevents unchecked magnitude. For product perturbations, ||delta P|| <= sum_j ||delta F_j|| prod_{i<j}||F_i+delta F_i|| prod_{i>j}||F_i||, by telescoping. Transformer residuals, normalization, nonlinearities and attention can amplify/suppress error, so measure logits and task quality. Check max coefficient norms, NaNs, overflow, cancellation, repeated composition.

## Pipeline
```mermaid
flowchart LR
 A[Local teacher] --> B[Tensor inventory and activation capture]
 B --> C[Fixed and mixed candidate fits]
 C --> D[Actual NPC1 bytes and CPU microbench]
 D --> E[Selection split Pareto filter]
 E --> F[Freeze graph and coefficients]
 F --> G[Independent test split and real layer replacement]
 G --> H{Non-inferiority and resource gates}
 H -->|Pass| I[Whole-model allocator and native kernels]
 H -->|Fail| J[Reject or revise hypothesis]
```

NPC1 instruction file: magic NPC1, unsigned little-endian 32-bit header length, UTF-8 JSON dimensions/branches/opcodes/args/array dtype/shape/byte length, contiguous little-endian numeric payload. DIAG, PERM, BLOCK, KRON, BUTTERFLY, PAD, SLICE. ADD and SEQ encoded structurally. No full matrix materialization during execution. Reference fitter uses dense matrices offline. Workspace bound counts explicit arrays per single token, excludes interpreter, allocator and BLAS scratch; not measured RAM. No arbitrary-code loading. Do not accept untrusted packages without stronger parser size limits / fuzz testing.

Search pseudocode:
1. Inventory compatible shapes, sample calibration activations and held-out selection/test data.
2. Enumerate block groups, rank, graph types, diagonal scales; fit only calibration/weights.
3. Pack, reject over budget; measure warmed latency (multiple trials) and estimate workspace.
4. Pareto filter bytes, selection error, median latency and workspace; freeze candidate.
5. On deployment hardware, benchmark actual cold and warm execution and workspace; future search adds permutation, depth, coefficient dtype and native kernels. Solve multiple-choice knapsack across projections under global memory cap; use measured quality interaction to re-evaluate joint choices. Never infer whole-model quality by averaging projection errors.

## Qwen2.5-32B-Instruct theoretical inventory
Config https://huggingface.co/Qwen/Qwen2.5-32B-Instruct/raw/main/config.json : L=64, h=5120, FFN=27648, 40 query heads, 8 KV heads, head_dim=128, V=152064, untied embedding/head. Expected projection shapes: q/o 5120×5120, k/v 1024×5120, gate/up 27648×5120, down 5120×27648; model tensor count and biases must still be checked against actual checkpoint index. Expected total 32,763,876,352 independent parameters including biases and norms; FP16 about 65.53 GB, raw INT4 about 16.38 GB. Untied embedding and head alone 1,557,135,360 coefficients, FP16 3.11 GB, INT4 0.779 GB. KV FP16 2*64*8*128*2=262144 bytes/token; 512 tokens=128 MiB. A full physical 2 decimal GB is 1907.35 MiB.

Illustrative, untested budget (not a fitted graph): 32 Kronecker terms per matrix, factor split 64 on compatible dimensions, factorize embeddings and head as well. Estimated FP16 coefficients plus norm/bias payload 602.84 MiB; projection-only ~19.63B MAC/token, excluding attention, norms, nonlinearities and logits overhead outside counted projection operations. Such compression may destroy quality; the prototype uses FP32 and does not implement this whole-model graph. Actual metadata and alignment, tokenizer, kernels, load path and dequantization need separate accounting.
| budget bucket | MiB placeholder cap |
|---|---:|
| OS/services/filesystem resident | 600 |
| coefficient payload illustrative | 603 |
| KV context 512 FP16 | 128 |
| runtime/interpreter/activation/temp | 250 |
| metadata/tokenizer | 40 |
| headroom | 286 |
| total | 1907 |
OS overhead is a planning assumption, not Windows or Linux measurement. If actual OS/platform leaves less, reject target. Independent small trained model is mandatory practical comparator. Conversion machine separately needs original weights and SVD/training workspace, potentially hundreds of GB; the target cannot perform conversion. No actual bandwidth, power or deployment RAM measurement here. Existing CNO AUDIT_LOCAL.ps1 captures available local info without installs.

## Experimental gates and ablations (proposed before real runs)
G0: exact synthetic ops round-trip within FP32 tolerances, reject malformed files and dense-negative compression.
G1: small existing real checkpoint; capture disjoint calibration/selection/test, log tensor inventory and checkpoint hashes; compare baseline dense FP32, actual INT4 with scales and runtime, independent SVD, direct layer sharing, CNO, fixed block, Kron, Butterfly/ACDC, Monarch, mixed NPC, independently trained small model. Same prompts, tokenization, context, seed, task splits, machine. Match actual bytes including metadata, compare equal quality too. Current benchmark only compares fixed structured and mixed search menus; other baselines are not yet evaluated side-by-side.
G2: provisional non-inferiority margins to approve/freeze before real results: perplexity relative increase <=5%, reasoning/factual exact-match absolute decrease <=2 percentage points, 95% paired bootstrap CI upper bound below margins; quality tests held out and at least 3 seeds. Use adequate sample size via power analysis. Component activation relative error <=0.05 is screening, not proof.
G3: replace one, then several projections; separate zero-fine-tune and teacher-guided fine-tuned variants, with compute/data reported. Whole model only after G2; greedy and joint allocations.
G4: 2GB physical device, no swap/network, fixed context and batch; record physical system peak including OS and filesystem, page faults, logical/physical I/O, cold/warm TTFT and tok/s, power integrated joules/generated token if supported, repeats >=10 separate cold/warm runs. Record platform and instrumentation limitations. No extrapolation from CPU component times.
Ablations: fixed vs mixed; remove DIAG, PERM, butterfly, block, Kron, ADD; weight vs activation fit; equal coefficient precision vs mixed precision; individual vs global sizing; calibration size and distribution shift; teacher fine-tune vs no tune. Report all unsuccessful trials.
Falsification: if mixed search cannot dominate any simpler baseline at matched quality, real bytes and latency (with CIs), or any quality gate fails, reject claimed advantage; if system peak exceeds cap, target fails regardless of compression. Independent reproducer gets pinned code, weights hash, splits hash, seed, hardware profile and commands; independently verify raw logs, no access to test labels during fitting.

## Roadmap / outstanding
program.py harden parser, add bounded depth/branch checks before allocation; native C++ kernels and allocator liveness.
compiler.py implement measured workspace, broad graph search, real INT4/ACDC and CNO comparison, global allocator; not yet done.
run_real_model.py run on supported local checkpoint, add teacher generation and reasoning/factual evaluator, timing & memory trace and hash manifests; no local checkpoint here.
benchmark.py add real paired baseline harness, statistical CI and independent replication. Current synthetic results are measured on cloud CPU only.
