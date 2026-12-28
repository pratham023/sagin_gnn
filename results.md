## Results

The GNN critic ranked 128 candidate associations per instance and sent the top 16 to the exact power-control follower. It found a feasible solution on **all 64 held-out instances**. With the same 16 follower evaluations, Stackelberg found feasible solutions on **62 of 64**.

On those 62 shared cases, the GNN used less transmit power in **55 cases (88.71%)**. The geometric mean of the GNN-to-Stackelberg power ratios was **0.346**, equivalent to a **65.4% reduction**. The trade-off was runtime. The GNN took **13.04 ms** per instance versus **5.49 ms** for Stackelberg at the same budget.

### Feasibility, power and runtime

Each simulated network had 30 transmitters, 10 users and 6 slices. An instance was feasible when every user met both rate and latency targets and the network respected node power budgets and slice capacities. Power statistics include only feasible instances. User violations measure the percentage of users who missed either target.

| Method | Feasible | User violations | Mean power (W) | Median power (W) | ms/instance |
|:---|---:|---:|---:|---:|---:|
| Paper-style Stackelberg, primal-dual (Q=30) | 4/64 (6.25%) | 24.3750% | 104.5848 | 104.7459 | 36.0823 |
| Stackelberg, exact (Q=16) | 62/64 (96.875%) | 0.3125% | 0.0155 | 0.0065 | 5.4892 |
| Stackelberg, exact (Q=32) | 64/64 (100%) | 0% | 0.0220 | 0.0044 | 8.1160 |
| Stackelberg, exact (Q=64) | 64/64 (100%) | 0% | 0.0049 | 0.0029 | 13.3430 |
| **GNN critic, exact (top 16 of 128)** | **64/64 (100%)** | **0%** | **0.0042** | **0.0021** | **13.0404** |

### Paired power comparison

For each baseline, we compared only instances where both methods were feasible. The ratio is the geometric mean of per-instance GNN power divided by baseline power. Values below 1 favor the GNN.

| Stackelberg baseline | Shared cases | Power ratio | 95% confidence interval | GNN used less power |
|:---|---:|---:|---:|---:|
| Primal-dual (Q=30) | 4 | 1.692e-5 | 8.587e-6 to 3.332e-5 | 4/4 (100%) |
| Exact (Q=16) | 62 | 0.346 | 0.280 to 0.428 | 55/62 (88.71%) |
| Exact (Q=32) | 64 | 0.526 | 0.398 to 0.695 | 45/64 (70.31%) |
| Exact (Q=64) | 64 | 0.890 | 0.680 to 1.165 | 32/64 (50%) |

### What changes with the follower budget?

- **Search efficiency.** Across budgets of 2, 4, 8, 16, 32 and 64 follower evaluations, GNN screening achieved a lower mean score at every budget tested. The score combines log transmit power with penalties for constraint violations. Most of the GNN's improvement came in the first 16 evaluations.
- **Larger budgets.** With 16 evaluations, the GNN achieved full feasibility in about the same time as Stackelberg with 64. The GNN used less power in half the cases, and the confidence interval includes 1. This run does not establish a power advantage over Q=64.
- **Paper-style baseline.** Only four instances were feasible with this primal-dual implementation. Its power estimates describe those four cases and may depend on solver settings. The exact-follower comparisons better isolate the effect of candidate ranking.

<details>
<summary>Simulator checks and training logs</summary>

The simulator produced tensors of shape `(64, 30, 10)` for channel gain (`g`) and propagation delay (`tp`), and `(64, 10)` for rate (`r`) and latency (`tau`) targets.

| Node type | Nodes | Mean channel gain (dB) | Mean propagation delay (ms) | Mean ICI fraction |
|:---|---:|---:|---:|---:|
| TN | 10 | -101.5 | 0.0088 | 0.00e+00 |
| UAV | 9 | -101.7 | 0.0087 | 2.05e-08 |
| HAPS | 7 | -107.9 | 0.0782 | 9.83e-08 |
| LEO | 4 | -127.1 | 2.3144 | 5.55e-03 |

The exact follower labelled **12,288 candidates** (256 training instances × 48 candidates) in **3 seconds**. The three-layer GNN critic had **125,953 parameters** and trained for **1,500 steps in 82 seconds**.

| Instances labelled | 32 | 64 | 96 | 128 | 160 | 192 | 224 | 256 |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|
| Elapsed time (s) | 1 | 1 | 1 | 2 | 2 | 2 | 3 | 3 |

| Step | Training loss |
|---:|---:|
| 0 | 3.385 |
| 187 | 1.048 |
| 374 | 0.885 |
| 561 | 1.051 |
| 748 | 0.880 |
| 935 | 1.041 |
| 1122 | 0.877 |
| 1309 | 0.851 |
| 1496 | 0.741 |
| 1499 | 0.836 |

</details>

**Next experiments.** Increase the candidate pool, train on more instances, vary the network size with `gen_instances(nTN=..., J=...)`, and test whether local search guided by the critic improves candidate quality.
