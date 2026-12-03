# test 1
import numpy as np
from sim_core import DATA_RATE_BPS, Sender, Simulation


def run_single_flow_convergence(
    protocol: str, seed: int = 42, duration: float = 0.05
) -> dict:
    buf_kb = 160.0 if protocol == "aimd" else None
    sim = Simulation(sim_duration=duration, seed=seed, data_buf_override_kb=buf_kb)
    s0 = Sender(
        sender_id=0, sim=sim, protocol=protocol, start_time=0.0, initial_rate_bps=500e6
    )
    sim.add_sender(s0)
    sim.run()

    sample_times = np.arange(0.0, duration, 10e-6)
    sampled_rates = []
    hist = s0.rate_history
    idx = 0
    cur_rate = hist[0][1] if hist else 0.0
    for t in sample_times:
        while idx + 1 < len(hist) and hist[idx + 1][0] <= t:
            idx += 1
            cur_rate = hist[idx][1]
        sampled_rates.append(cur_rate)

    rates_arr = np.array(sampled_rates)
    target = 0.90 * (DATA_RATE_BPS if protocol.startswith("scp") else 8.0e9)
    hit = np.where(rates_arr >= target)[0]
    conv_ms = float(sample_times[hit[0]] * 1e3) if len(hit) > 0 else float("nan")
    steady = rates_arr[len(rates_arr) // 2 :]
    cov = float(np.std(steady) / max(np.mean(steady), 1.0))
    util_pct = ((sim.fabric.data_tx_bytes * 8.0) / (duration * DATA_RATE_BPS)) * 100.0

    return {
        "protocol": protocol,
        "conv_95_ms": conv_ms,
        "steady_cov": cov,
        "avg_data_q_kb": sim.fabric.data_queue.avg_occupancy_kb(duration),
        "data_util_pct": util_pct,
    }
