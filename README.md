# Reproduction and Adaptive Momentum Extension of the Stand-in Control Protocol (SCP)

A discrete-event Python simulation reproducing the **Stand-in Control Protocol (SCP)** from Xu et al. (IEEE INFOCOM DCPerf 2019) and evaluating an **asymmetric adaptive momentum extension** $(m^+, m^-)$ against **TCP AIMD** and **PCC Vivace** across an $N$-to-1 datacenter dumbbell topology.

## Project Overview

Traditional datacenter congestion control mechanisms react only after switch queues grow or packets are dropped, leading to bufferbloat, latency jitter, and incast throughput collapse. SCP addresses this by logically partitioning a link into:
- **Control Channel ($C_c$):** Carries lightweight **84-byte** stand-in probe packets over a dedicated **500 Mbps** (5%) channel with a **10 KB** DropTail queue and strict scheduling priority.
- **Data Channel ($C_d$):** Carries **1500-byte** data packets over a **9.5 Gbps** (95%) channel with a **190 KB** DropTail queue, gated by credits returned from uncorrupted stand-in probes.

To address slow ramp-up and underutilization under short or sparse workloads, this project introduces asymmetric momentum parameters $(m^+, m^-)$ that dynamically update utility weights $(w, b)$ each epoch ($\Delta T = 2 \times \text{RTT}_{\text{base}} = 80\ \mu\text{s}$) based on observed control-channel loss.

## Repository Structure

- `sim_core.py` — Simulation constants, `Event` heap entry, `DropTailQueue`, `DumbbellSwitchFabric`, `Sender` (SCP, SCP-Momentum, TCP AIMD, and PCC Vivace), and the `heapq`-based `Simulation` engine.
- `metrics.py` — Fairness evaluation via Jain's Fairness Index.
- `exp_convergence.py` — Single-flow convergence, rate Coefficient of Variation (CoV), average data queue occupancy, and data-channel utilization (`10 us` sampling across deterministic seeds `[42, 101, 2024]`).
- `exp_fairness.py` — Multi-flow fairness across 4 staggered senders (`t = 0.0, 0.2, 0.4, 0.6 s`) evaluated over the steady-state window `[0.65 s, 0.80 s]`.
- `exp_incast.py` — Synchronized incast sensitivity experiments sweeping sender counts $M \in \{8, 16, 32, 64\}$, flow sizes (`32 KB`, `128 KB`, `256 KB`), and momentum pairs `(m+, m-)`.
- `main.py` — Entrypoint running all three experiment suites sequentially and printing summary metrics.

## Requirements & Running the Simulation

- **Python:** 3.10+ (tested with Anaconda Python)
- **Dependencies:** `numpy` (plus Python standard library `heapq`, `random`, `dataclasses`, `typing`)

Run the full experiment suite from the project root:

```bash
python main.py