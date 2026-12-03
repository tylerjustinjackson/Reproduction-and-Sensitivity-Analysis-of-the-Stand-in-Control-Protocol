# test 2
# from metrics import jains_fairness_index
from sim_core import Sender, Simulation


def run_multi_flow_fairness(
    protocol: str, seed: int = 101, duration: float = 0.8
) -> dict:
    sim = Simulation(sim_duration=duration, seed=seed)
    for i, t0 in enumerate([0.0, 0.2, 0.4, 0.6]):
        sim.add_sender(
            Sender(
                sender_id=i,
                sim=sim,
                protocol=protocol,
                start_time=t0,
                initial_rate_bps=500e6,
            )
        )
    sim.run()

    # Measure steady-state throughput over [0.65 s, duration] after all flows have joined
    win_start = 0.65
    win_dur = max(1e-6, duration - win_start)
    rates_gbps = []
    for s in sim.senders.values():
        acked_in_win = sum(
            sz for t_ack, sz in s.ack_history if win_start <= t_ack <= duration
        )
        rates_gbps.append((acked_in_win * 8.0) / (win_dur * 1e9))

    return {
        "protocol": protocol,
        "jains": jains_fairness_index(rates_gbps),
        "rates_gbps": [round(r, 3) for r in rates_gbps],
    }
