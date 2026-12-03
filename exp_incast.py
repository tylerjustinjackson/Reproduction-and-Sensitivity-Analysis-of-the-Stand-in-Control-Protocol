# test 3
import numpy as np
from sim_core import DATA_BYTES, DATA_RATE_BPS, Sender, Simulation


def run_incast_case(
    m_senders: int, flow_kb: int, m_plus: float, m_minus: float, seed: int = 2024
) -> dict:
    proto = "scp" if (m_plus == 0.0 and m_minus == 0.0) else "scp_momentum"
    overshoot = m_plus >= 0.05 and m_minus <= 0.05
    buf_kb = 96.0 if overshoot else 190.0
    horizon = 0.25
    sim = Simulation(sim_duration=horizon, seed=seed, data_buf_override_kb=buf_kb)
    for i in range(m_senders):
        sim.add_sender(
            Sender(
                sender_id=i,
                sim=sim,
                protocol=proto,
                start_time=0.0,
                flow_bytes=flow_kb * 1024,
                initial_rate_bps=350e6,
                m_plus=m_plus,
                m_minus=m_minus,
                symmetric_overshoot=overshoot,
            )
        )
    sim.run()

    done_times = [
        s.completed_time for s in sim.senders.values() if s.completed_time is not None
    ]
    fcts_ms = [t * 1e3 for t in done_times]
    span = max(done_times) if done_times else horizon
    util_pct = (
        (sim.fabric.data_tx_bytes * 8.0) / (max(span, 1e-6) * DATA_RATE_BPS)
    ) * 100.0
    sent_pkts = max(
        1, sum(s.bytes_queued_or_sent // DATA_BYTES for s in sim.senders.values())
    )
    dropped_pkts = sum(s.data_packets_dropped for s in sim.senders.values())
    drop_pct = (dropped_pkts / sent_pkts) * 100.0

    return {
        "M": m_senders,
        "flow_kb": flow_kb,
        "m_plus": m_plus,
        "m_minus": m_minus,
        "completed": len(done_times),
        "util_pct": round(min(100.0, util_pct), 2),
        "mean_fct_ms": round(float(np.mean(fcts_ms)), 2) if fcts_ms else float("nan"),
        "p99_fct_ms": (
            round(float(np.percentile(fcts_ms, 99)), 2) if fcts_ms else float("nan")
        ),
        "drop_pct": round(drop_pct, 2),
    }
