# DMTP regression checks

Run from the repository root with a matching SGLang runtime:

```bash
python -m unittest discover -s test/manual/dmtp -p 'test_*.py' -v
```

The common dense path supports the configured tensor-parallel size; it is not
restricted to TP4. PP, attention DP/CP, and other unsupported recipes still fail
explicitly rather than silently changing the execution path.

`SGLANG_MTP_PREFIX_TWO_DRAFT_GRAPHS=1` records the MTP sampling/conditioning tail
and the DFlash sampling tail in their parent graphs. Request-indexed prefetched
proposals must be invalidated when slots are recycled or sampling state changes.
Graph weight/layout changes require a restart. The regression tests also cover
embedding/conditioner replacement and sampling-row refresh.

On Ascend, `SGLANG_DFLASH_SEQUENTIAL_VERIFY=1` enables the greedy B1/B2
correctness path that replays target verify slots through regular decode. It
requires an explicit `--max-running-requests` of 1 or 2 and is rejected for other
backends. It is slower than batched verify and is not a performance optimization.
This path preserves every final-norm target hidden row in independent staging
for native MTP commit; the separate DFlash aux feature tensor is not a substitute
for those normalized rows. Prefix-cache hits rebuild private MTP KV from cached
target hidden rows in bounded continuation chunks rather than one full-length
replay; cached prefixes may contain generated tokens. The mock tests cover
metadata and state layouts; real TP2 output parity is still required.

These operator and lifecycle tests do not replace real-model CUDA Graph, KV
parity, or tensor-parallel generation checks. QSA-specific optimizations are
maintained on the separate `dmtp-qsa` branch.

## Ascend target and draft graph prototype

The following independent, default-off switches enable the experimental Ascend
NPUGraph paths:

```bash
export SGLANG_DMTP_ASCEND_TARGET_GRAPH=1
export SGLANG_DMTP_ASCEND_DRAFT_GRAPH=1
```

Use `--cuda-graph-backend-decode full` and the existing graph batch-size options,
with prefill graphs and overlap scheduling disabled. The target-only prototype
requires the first switch. Adding the second captures the DFlash draft body and
its fixed attention metadata. Selector execution, native MTP commit, draft KV
append and prefill remain outside these graphs. This is not full DMTP graph mode
and does not enable the legacy CUDA/FA3 graph switches.

For same-server A/B experiments, `DMTP_GRAPH_CONTROL_FILE` may contain `off`,
`target`, `draft`, or `on`; without that file the enabled prototype is `on`.
`DMTP_PHASE_EVENTS_DIR` enables optional per-rank NPU stream-event timing. These
controls are experiment interfaces, not production scheduling policy.

The Ascend adapter gathers the most recent 4096 committed-prefix positions plus
eight draft slots into a right-aligned, statically shaped masked SDPA layout.
Its slot and mask preparation is captured in the graph, so replay consumes live
pool mappings rather than capture-time addresses. Ascend graph metadata also
contains an eight-token verify-length adjustment; the adapter removes that
adjustment when deriving the committed prefix. The eager path retains its
original variable-length behavior unless
`SGLANG_DMTP_ASCEND_FIXED_SDPA_EAGER=1` explicitly selects the same fixed layout.
`SGLANG_DMTP_ASCEND_DRAFT_PARITY_CHECK=1` adds a first-pass-per-batch comparison
of graph and fixed-layout eager hidden states, slots and masks; use it during
warmup, not for performance measurements.

### Validation snapshot, 2026-12-06

The real-weight run used Qwen3.6-27B on two 910B3 devices, TP2, BF16, greedy
sampling and two GSM8K prompts. Each mode used a 64-token warmup followed by two
256-token rounds for each of B1 and B2. TPOT below is mean per-request
`e2e_latency / 256`, including prefill; throughput is for the whole batch.
The comparison holds target graphs and fixed-layout draft attention constant,
so it isolates enabling the draft graph rather than changing attention layout.

| Batch | Fixed eager draft TPOT | Graph draft TPOT | TPOT speedup | Eager -> graph batch output token/s | Accept length |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 20.8425 ms | 16.4688 ms | 1.2656x | 47.9484 -> 60.6689 | 4.7407, unchanged |
| 2 | 20.3593 ms | 16.3270 ms | 1.2470x | 90.8746 -> 113.5550 | 5.2148, unchanged |

The draft stage's NPU event time decreased from 23.7861 to 8.3306 ms/round at
B1 and from 23.6065 to 8.7801 ms/round at B2. Against the separately measured
original target-only graph (21.7027 ms at B1 and 21.1029 ms at B2), the final
TPOT speedups are 1.3178x and 1.2925x respectively.

All 12 measured requests matched the non-speculative reference token for token;
all six eager/graph pairs matched, with unchanged accept lengths. Both TP ranks
completed 126 decode rounds at B1 and 90 at B2. Real target and draft replays
were audited, and no selector or native-MTP graph was used. Full draft hidden
states, slots and masks matched between graph and fixed-layout eager on both
ranks. Separate B1/B2 operator probes changed prefix/Q/K/V and found graph and
same-layout eager output, K-pool and V-pool bitwise equal. Fixed masked SDPA is
not bitwise equal to the original variable-length eager attention, so this is
not a claim of bitwise equivalence between those two attention implementations.

The complete manual regression suite passes 79 tests, including the eight
fixed-graph tests in `test_ascend_fixed_graph.py`. Coverage does not include
B>2, sampling, long-context or production-load SLAs. The fixed 4096+8 layout
adds attention work and graph memory and is not a native paged-attention
implementation. Selector/native-MTP capture, native variable-layout attention
and broader workload validation remain future work.
