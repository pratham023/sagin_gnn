# GNN-Guided Network Slicing for Space-Air-Ground Integrated Networks (SAGIN)

A PyTorch implementation of a **GNN critic** that makes the leader's search in a Stackelberg-style network-slicing solver far more efficient. The project re-implements the system model of a SAGIN slicing paper (terrestrial nodes, UAVs, HAPS and LEO satellites serving users with six slice QoS profiles), builds Stackelberg baselines, and adds a graph neural network that screens candidate slice associations before the expensive power-optimisation step runs.

Everything lives in one self-contained notebook, `SAGIN_GNN_vs_Stackelberg.ipynb`. It needs only PyTorch, NumPy, pandas and matplotlib (all preinstalled on Google Colab).

> **Read the [Limitations](#limitations-and-honest-caveats) section before citing any number.** This is an independent re-implementation, not the authors' code, and absolute results do not match the paper.

---

## Table of contents

1. [Problem](#problem)
2. [Approach](#approach)
3. [How the GNN critic works](#how-the-gnn-critic-works)
4. [Quick start](#quick-start)
5. [Repository contents](#repository-contents)
6. [Results](#results)
7. [Limitations and honest caveats](#limitations-and-honest-caveats)
8. [Configuration](#configuration)
9. [Possible extensions](#possible-extensions)
10. [Reference](#reference)

---

## Problem

A SAGIN has four transmitter types: terrestrial nodes (TN), UAVs, high-altitude platforms (HAPS) and LEO satellites. Users arrive with one of six slice profiles (for example eMBB, URLLC), each with a rate target and a latency target.

For one network snapshot we must decide:

- **Association `z`:** which transmitters serve which user, on which slice. This is a binary decision per (transmitter, user, slice).
- **Power `θ`:** how much of each transmitter's power budget goes to each link.

The goal is to **minimise total transmit power** subject to:

| Constraint | Meaning |
|---|---|
| Rate | Each user's total rate meets its target |
| Latency | Transmission + queueing (M/M/1) + propagation delay stays under the target on every active link |
| Power budget | Each transmitter's power fractions sum to at most 1 |
| Slice capacity | Each slice's total rate stays under its cap |
| Coverage | Each user has at least one link |

Interference couples the links: one link's power is another link's noise. The problem is a mixed-integer, non-convex program.

## Approach

The classical way to solve it is a **Stackelberg game** with two levels:

- **Leader:** proposes a candidate association `z`.
- **Follower:** for that `z`, finds the transmit powers and reports the resulting power and QoS outcome.

The leader tries many candidates and keeps the best. The follower is the expensive part: it is an iterative optimisation that must run once per candidate.

**This project's idea:** do not run the follower on every candidate. Instead, a GNN predicts each candidate's outcome, and the follower runs only on the most promising few.

```
 network snapshot
        │
        ▼
 ┌───────────────────┐   128 random, interference-aware
 │ greedy candidate  │   association plans
 │ builder (leader)  │──────────────┐
 └───────────────────┘              ▼
                          ┌───────────────────┐
                          │    GNN critic     │  scores all 128
                          │ (one batched pass)│  in one forward pass
                          └─────────┬─────────┘
                                    │ top 16 by predicted score
                                    ▼
                          ┌───────────────────┐
                          │ exact follower    │  min-power control
                          │ (Foschini-Miljanic│  on 16 plans only
                          └─────────┬─────────┘
                                    ▼
                     best feasible plan + powers
```

### Methods compared

| Method | Leader | Follower |
|---|---|---|
| **Paper-style Stackelberg** | Q=30 greedy candidates | Projected primal-dual gradient steps on a surrogate utility (as described in the paper) |
| **Stackelberg + exact follower** | Q ∈ {16, 32, 64} greedy candidates | Exact minimum-power control (Foschini-Miljanic fixed point) |
| **GNN critic (ours)** | 128 greedy candidates screened by the GNN, top 16 kept | Exact minimum-power control |

The second row is the fair baseline. It uses the same leader and the same follower as our method, so any difference comes from the screening.

### Why an exact follower

For a fixed association, the problem is close to classical power control: each link has a minimum rate (the latency target becomes a minimum rate through `T = L/R + T_queue + T_prop`), and the cheapest feasible powers come from a fixed-point iteration. This gives a strictly feasible, minimum-power answer, which a surrogate-utility gradient method does not guarantee.

## How the GNN critic works

A **candidate** is one complete association plan for the whole network, not a single node. The **critic** is a GNN that takes a plan and predicts the score the follower would produce:

```
score = log10(total power in W) + penalties for unmet QoS      (lower is better)
```

**Graph.** A bipartite graph with transmitters on one side and users on the other, fully connected because interference arrives from transmitters that are not serving a user.

| Element | Features |
|---|---|
| Transmitter node | type (one-hot), transmit power, antenna gain, bandwidth, speed, number of links in the candidate |
| User node | rate target, latency target, rate coverage of the candidate under an equal power split |
| Edge (transmitter, user) | channel gain, SNR, achievable-rate ratio, latency ratio, distance, Doppler ICI, and for the candidate: links given, per-link SINR and rate under an equal power split |
| Global | peak slice load, fraction of slices in use |

**Model.** Three layers of edge-aware message passing. Each layer forms a message from `(transmitter, user, edge)`, updates the edge, then updates every node from the mean and max of its incoming messages plus a global context vector. A readout averages the node embeddings and an MLP outputs one scalar. This generalises the plain GCN: instead of fixed degree-based weights, the message function is learned and uses edge features. The model is permutation-equivariant and has no dependence on network size.

**Training.** Supervised regression:

1. Generate random snapshots and greedy candidates.
2. Run the exact follower on each to get the true score.
3. Fit the critic with a smooth-L1 loss.

**Inference.** Generate a pool, score it in one batched pass, run the follower on the top few, return the best.

## Quick start

### Google Colab (recommended)

1. Upload `SAGIN_GNN_vs_Stackelberg.ipynb` to [Colab](https://colab.research.google.com/).
2. Choose a GPU runtime (Runtime → Change runtime type).
3. Run all cells.

No installation step is needed. Set `MODE = "quick"` in the configuration cell for a smoke test.

### Local

```bash
pip install torch numpy pandas matplotlib jupyter
jupyter notebook SAGIN_GNN_vs_Stackelberg.ipynb
```

### Run time

Measured on a 2-core CPU sandbox (not timed on Colab):

| Mode | Instances to label | Critic steps | Test instances | Approx. wall-clock |
|---|---|---|---|---|
| `quick` | 96 | 400 | 32 | about 6 minutes |
| `standard` | 256 | 1500 | 64 | about 20 minutes |

A GPU should be faster.

## Repository contents

```
SAGIN_GNN_vs_Stackelberg.ipynb    # the whole project
README.md
```

The notebook is organised as follows:

| Section | Contents |
|---|---|
| System model | Instance generator (channels, shadowing, fading, Doppler ICI, delays, queues), differentiable physics (SINR, rate, latency), constraint metrics, exact power control |
| Baselines | Greedy candidate builder, paper-style primal-dual follower, Stackelberg solvers |
| GNN critic | Feature builder, message-passing layers, critic, dataset labelling, training, inference |
| Evaluation | Results table, paired statistics, quality-versus-budget curve, power and feasibility plots |

## Results

Standard mode, 64 held-out instances, 30 nodes (10 TN, 9 UAV, 7 HAPS, 4 LEO), 10 users, 6 slices. Power is averaged over feasible instances only.

| Method | Feasible | Mean power (W) | Median power (W) | ms / instance |
|---|---|---|---|---|
| Paper-style Stackelberg (Q=30) | 6.3% | 104.6 | 104.7 | 36 |
| Stackelberg + exact follower, Q=16 | 96.9% | 0.0155 | 0.0065 | 5.5 |
| Stackelberg + exact follower, Q=32 | 100% | 0.0220 | 0.0044 | 8.1 |
| Stackelberg + exact follower, Q=64 | 100% | 0.0049 | 0.0029 | 13.3 |
| **GNN critic** (pool 128, top 16) | **100%** | **0.0042** | **0.0021** | 13.0 |

These come from a GPU Colab run. A CPU run in my own sandbox gave the same ordering with different absolute timings.

**Quality versus follower budget.** Mean score (lower is better) after `b` follower evaluations per instance:

| `b` | 2 | 4 | 8 | 16 | 32 | 64 |
|---|---|---|---|---|---|---|
| Random greedy candidates | 1.65 | -0.43 | -1.39 | -1.87 | -2.27 | -2.51 |
| GNN-screened candidates | -2.45 | -2.52 | -2.57 | -2.62 | -2.63 | -2.63 |

### What the results show

- **Search efficiency is the clear win.** With the same number of follower runs, the GNN-screened search reaches far better solutions. At Q=16 the GNN's median power is about 3 times lower, and a paired comparison in my runs excludes parity.
- **It matches a 4 times larger search.** Running the follower on 16 GNN-selected candidates gives power comparable to running it on 64 random ones, with equal or slightly lower median power.
- **Wall-clock time is a tie** with Q=64 (13.0 versus 13.3 ms). Ranking the pool costs about as much as the follower runs it saves at this problem size.
- **The advantage over Q=64 is small.** In one of my runs the paired confidence interval included no difference. Treat it as "matches", not "clearly beats", until tested on more instances.
- **Mean power is noisy.** A few hard instances dominate it (note that Q=32's mean exceeds Q=16's). Prefer the medians or the paired ratio the notebook prints.

## Limitations and honest caveats

- **Independent re-implementation.** This is not the authors' code. Constants follow the paper's Table I as I understood it, and some modelling choices were my own assumptions. Verify them against the paper before comparing to its figures. Absolute numbers will differ.
- **Assumptions I made:**
  - Packet size is 2^10 bytes times a per-slice factor.
  - A node's bandwidth is split equally among its links.
  - ICI is modelled as a fraction `(π²/3)(f_D·T_s)²` of the received signal power.
  - Noise is -174 dBm/Hz plus a 7 dB noise figure.
  - Latency is enforced per link.
  - Slice capacity is 400 Mbps.
- **The candidate set is my own construction.** The paper does not say how its candidate set `Z` is built. I wrote a randomised, interference-aware greedy builder, and every method uses it.
- **The paper-style baseline is not faithful.** My version of the primal-dual follower meets QoS on only about 5 to 6% of instances, and its power figures are therefore not comparable. This may reflect my implementation and step sizes. Do not read the gap as the GNN beating the paper's reported results.
- **The GNN does not beat a Stackelberg search with a very large Q.** It makes a given quality cheaper to reach in follower evaluations. It is a ranker, not a solver: the final answer always comes from the exact follower.
- **Single scale.** All results are at 30 nodes and 10 users. Behaviour at other sizes, and any wall-clock advantage there, is untested.
- **Small test set.** 64 instances per run, one training seed.
- **Earlier design that did not work.** A first attempt had the GNN output powers directly and trained with a constrained loss; it left most instances infeasible and was dropped in favour of the critic design.

## Configuration

Set in the configuration cell:

| Key | Meaning | quick | standard |
|---|---|---|---|
| `n_train` | Instances labelled for critic training | 96 | 256 |
| `Qdata` | Candidates per training instance | 48 | 48 |
| `steps` | Critic training steps | 400 | 1500 |
| `n_test` | Held-out evaluation instances | 32 | 64 |
| `pool` | Candidates the critic screens | 128 | 128 |
| `top` | Candidates kept for the exact follower | 16 | 16 |
| `Qbase` | Reference Stackelberg budget | 32 | 32 |

Network size is set through the instance generator, for example `gen_instances(32, nTN=20, nUAV=18, nHAPS=14, nLEO=8, J=20)`. The GNN has no size-dependent parameters, so a trained critic can be applied to other sizes, but its accuracy there has not been checked.

## Possible extensions

- Larger and more varied test sets, with paired confidence intervals on all comparisons.
- Larger networks and larger pools, where the follower cost grows and a wall-clock gain is more likely.
- Using the critic inside the candidate builder, for example critic-guided local search over associations.
- Training the critic on its own selected candidates (iterating data collection and training).
- Temporal GNNs that anticipate satellite and UAV motion for proactive slicing.
- Checking optimality gaps against a global solver on tiny instances.

## Reference

This project implements and extends the system model of the network-slicing paper it was built from 
Power at Play for QoS-Aware Slice Assignment in SAGIN: A Stackelberg Game Approach Sudhir Kumar, Sharda Tripathi, and Sandeep Joshi, Department of Electrical and Electronics Engineering. Birla Institute of Technology and Science Pilani, Pilani Campus, Vidya Vihar, Pilani, Rajasthan 333031, India
