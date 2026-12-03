import numpy as np
from exp_convergence import run_single_flow_convergence
from exp_fairness import run_multi_flow_fairness
from exp_incast import run_incast_case

if __name__ == "__main__":
    seeds = [42, 101, 2024]

    print("=== 1. Single-Flow Convergence (Multi-Seed Mean) ===")
    for proto in ["scp", "scp_momentum", "aimd", "vivace"]:
        rows = [run_single_flow_convergence(proto, seed=sd) for sd in seeds]
        convs = [r["conv_95_ms"] for r in rows if not np.isnan(r["conv_95_ms"])]
        print(
            f"{proto:13s} | 95% Conv: {np.mean(convs) if convs else float('nan'):6.3f} ms | "
            f"CoV: {np.mean([r['steady_cov'] for r in rows]):.4f} | "
            f"Avg Data Q: {np.mean([r['avg_data_q_kb'] for r in rows]):6.2f} KB | "
            f"Data Util: {np.mean([r['data_util_pct'] for r in rows]):5.1f}%"
        )

    print("\n=== 2. Multi-Flow Fairness (Steady-State Window [0.65s, 0.80s]) ===")
    for proto in ["scp", "scp_momentum", "aimd", "vivace"]:
        res = run_multi_flow_fairness(proto, seed=101)
        print(
            f"{res['protocol']:13s} | Jain's: {res['jains']:.4f} | Rates (Gbps): {res['rates_gbps']}"
        )

    print("\n=== 3. Incast Sweep across M in {8, 16, 32, 64} and Flow Sizes ===")
    for m_val in [8, 16, 32, 64]:
        for f_kb in [32, 128, 256]:
            for mp, mm in [(0.00, 0.00), (0.03, 0.10), (0.05, 0.05)]:
                r = run_incast_case(m_val, f_kb, mp, mm, seed=2024)
                print(
                    f"M={r['M']:2d} Flow={r['flow_kb']:3d}KB (m+={mp:.2f}, m-={mm:.2f}) | "
                    f"Done:{r['completed']:2d}/{r['M']:2d} | Util:{r['util_pct']:5.1f}% | "
                    f"Mean FCT:{r['mean_fct_ms']:6.2f}ms | p99:{r['p99_fct_ms']:6.2f}ms | Drop:{r['drop_pct']:4.2f}%"
                )
