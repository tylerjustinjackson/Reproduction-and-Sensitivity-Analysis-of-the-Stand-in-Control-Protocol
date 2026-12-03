import heapq
import random
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
import numpy as np

PROBE_BYTES = 84
DATA_BYTES = 1500
CREDIT_PER_PROBE = DATA_BYTES

CTRL_RATE_BPS = 500e6  # 5% of 10 Gbps
DATA_RATE_BPS = 9.5e9  # 95% of 10 Gbps
CTRL_BUF_BYTES = 10 * 1024  # 10 KB DropTail queue
DATA_BUF_BYTES = 190 * 1024  # 190 KB DropTail queue

ACCESS_DELAY_S = 5e-6
CORE_DELAY_S = 10e-6
RTT_BASE_S = 2.0 * (ACCESS_DELAY_S + CORE_DELAY_S + ACCESS_DELAY_S)  # 40 us
EPOCH_S = 2.0 * RTT_BASE_S  # 80 us


@dataclass(order=True)
class Event:
    time: float
    seq: int
    kind: str = field(compare=False)
    payload: dict = field(compare=False, default_factory=dict)


@dataclass
class DropTailQueue:
    capacity_bytes: float
    bytes_in_queue: float = 0.0
    dropped_bytes: float = 0.0
    area_bytes_sec: float = 0.0
    last_update_time: float = 0.0

    # every time packets enter or leave
    def update_area(self, now: float) -> None:
        if now > self.last_update_time:
            self.area_bytes_sec += self.bytes_in_queue * (now - self.last_update_time)
            self.last_update_time = now

    # Models a FIFO buffer with a byte ceiling
    def enqueue(self, size_bytes: float, now: float) -> bool:
        self.update_area(now)
        if self.bytes_in_queue + size_bytes <= self.capacity_bytes + 1e-9:
            self.bytes_in_queue += size_bytes
            return True
        self.dropped_bytes += size_bytes
        return False

    def dequeue(self, size_bytes: float, now: float) -> None:
        self.update_area(now)
        self.bytes_in_queue = max(0.0, self.bytes_in_queue - size_bytes)

    def avg_occupancy_kb(self, total_time: float) -> float:
        return (self.area_bytes_sec / total_time) / 1024.0 if total_time > 0 else 0.0


class DumbbellSwitchFabric:
    def __init__(self, sim: "Simulation", data_buf_override_kb: Optional[float] = None):
        self.sim = sim
        self.ctrl_queue = DropTailQueue(CTRL_BUF_BYTES)
        buf_bytes = (
            data_buf_override_kb * 1024.0 if data_buf_override_kb else DATA_BUF_BYTES
        )
        self.data_queue = DropTailQueue(buf_bytes)
        self.ctrl_busy_until = 0.0
        self.data_busy_until = 0.0
        self.ctrl_tx_bytes = 0.0
        self.data_tx_bytes = 0.0

    def finalize_metrics(self, end_time: float) -> None:
        self.ctrl_queue.update_area(end_time)
        self.data_queue.update_area(end_time)

    def submit_forward_probe(self, sender_id: int, probe_id: int, now: float) -> None:
        sender = self.sim.senders[sender_id]
        if not self.ctrl_queue.enqueue(PROBE_BYTES, now):
            sender.epoch_probes_lost += 1
            sender.total_probes_lost += 1
            return

        start_tx = max(now, self.ctrl_busy_until)
        finish_tx = start_tx + (PROBE_BYTES * 8.0) / CTRL_RATE_BPS
        self.ctrl_busy_until = finish_tx
        self.sim.schedule(
            finish_tx,
            "PROBE_FWD_DONE",
            {"sender_id": sender_id, "probe_id": probe_id, "tx_time": start_tx},
        )

    def on_probe_fwd_done(
        self, sender_id: int, probe_id: int, tx_time: float, now: float
    ) -> None:
        self.ctrl_queue.dequeue(PROBE_BYTES, now)
        self.ctrl_tx_bytes += PROBE_BYTES
        rtt_sample = max(RTT_BASE_S, (now - tx_time) + RTT_BASE_S)
        self.sim.schedule(
            now + CORE_DELAY_S + ACCESS_DELAY_S,
            "PROBE_RETURN_RX",
            {"sender_id": sender_id, "probe_id": probe_id, "rtt_sample": rtt_sample},
        )

    def submit_data_packet(self, sender_id: int, size_bytes: int, now: float) -> None:
        sender = self.sim.senders[sender_id]
        if not self.data_queue.enqueue(size_bytes, now):
            sender.data_packets_dropped += 1
            sender.data_bytes_dropped += size_bytes
            sender.epoch_data_lost += 1
            sender.on_data_drop(now)
            return

        start_tx = max(now, self.data_busy_until)
        finish_tx = start_tx + (size_bytes * 8.0) / DATA_RATE_BPS
        self.data_busy_until = finish_tx
        self.sim.schedule(
            finish_tx,
            "DATA_DELIVERED",
            {"sender_id": sender_id, "size_bytes": size_bytes, "tx_time": start_tx},
        )

    def on_data_delivered(
        self, sender_id: int, size_bytes: int, tx_time: float, now: float
    ) -> None:
        self.data_queue.dequeue(size_bytes, now)
        self.data_tx_bytes += size_bytes
        rtt_sample = max(RTT_BASE_S, (now - tx_time) + RTT_BASE_S)
        self.sim.schedule(
            now + CORE_DELAY_S + ACCESS_DELAY_S,
            "DATA_ACK",
            {
                "sender_id": sender_id,
                "size_bytes": size_bytes,
                "rtt_sample": rtt_sample,
            },
        )


class Sender:
    def __init__(
        self,
        sender_id: int,
        sim: "Simulation",
        protocol: str = "scp_momentum",
        start_time: float = 0.0,
        flow_bytes: Optional[int] = None,
        initial_rate_bps: float = 500e6,
        epsilon: float = 0.05,
        eta: float = 1.25,
        w0: float = 1.05,
        b0: float = 2.5,
        m_plus: float = 0.03,
        m_minus: float = 0.10,
        jitter_s: float = 0.5e-6,
        symmetric_overshoot: bool = False,
    ):
        self.id = sender_id
        self.sim = sim
        self.protocol = protocol
        self.start_time = start_time
        self.flow_bytes = flow_bytes
        self.bytes_acked = 0
        self.bytes_queued_or_sent = 0
        self.completed_time: Optional[float] = None

        self.rate_bps = initial_rate_bps
        self.min_rate_bps = 50e6
        self.max_rate_bps = DATA_RATE_BPS

        self.epsilon = epsilon
        self.eta = eta
        self.w = w0
        self.b = b0
        self.w_min, self.w_max = 0.25, 2.5
        self.b_min, self.b_max = 0.2, 25.0
        self.m_plus = m_plus
        self.m_minus = m_minus
        self.jitter_s = jitter_s
        self.symmetric_overshoot = symmetric_overshoot

        self.half_epoch_start = start_time
        self.epoch_phase = 0
        self.u1: Optional[float] = None

        self.epoch_probes_sent = 0
        self.epoch_probes_lost = 0
        self.epoch_data_sent = 0
        self.epoch_data_lost = 0
        self.total_probes_lost = 0

        self.credit_bytes = float(DATA_BYTES)
        self.cwnd_bytes = 8.0 * DATA_BYTES
        self.srtt_s = RTT_BASE_S
        self.rtt_samples: List[float] = []
        self.prev_avg_rtt_s = RTT_BASE_S
        self.vivace_phase = 0
        self.vivace_half_start = start_time
        self.vivace_u_high = 0.0

        self.data_packets_dropped = 0
        self.data_bytes_dropped = 0
        self.rate_history: List[Tuple[float, float]] = []
        self.ack_history: List[Tuple[float, int]] = []

    @property
    def is_active(self) -> bool:
        return self.completed_time is None

    def start(self) -> None:
        self.sim.schedule(self.start_time, "FLOW_START", {"sender_id": self.id})

    def on_flow_start(self, now: float) -> None:
        self.rate_history.append((now, self.rate_bps))
        if self.protocol in ("scp", "scp_momentum"):
            self.half_epoch_start = now
            self._schedule_next_probe(now, self._active_test_rate())
            self.sim.schedule(
                now + (EPOCH_S / 2.0), "SCP_HALF_EPOCH", {"sender_id": self.id}
            )
        elif self.protocol == "vivace":
            self.vivace_half_start = now
            self._schedule_vivace_probe(now, self.rate_bps * (1.0 + self.epsilon))
            self.sim.schedule(
                now + (EPOCH_S / 2.0), "VIVACE_HALF_EPOCH", {"sender_id": self.id}
            )
        elif self.protocol == "aimd":
            self._schedule_aimd_packet(now)

    def _active_test_rate(self) -> float:
        factor = (1.0 + self.epsilon) if self.epoch_phase == 0 else (1.0 - self.epsilon)
        return max(self.min_rate_bps, min(self.max_rate_bps, self.rate_bps * factor))

    def _schedule_next_probe(self, now: float, test_rate_bps: float) -> None:
        if not self.is_active or now >= self.sim.sim_duration:
            return
        interval_s = (PROBE_BYTES * 8.0) / max(test_rate_bps, 1.0)
        jitter = (
            self.sim.rng.uniform(-self.jitter_s, self.jitter_s)
            if self.jitter_s > 0
            else 0.0
        )
        next_t = max(now + 1e-7, now + interval_s + jitter)
        if next_t < self.half_epoch_start + (EPOCH_S / 2.0):
            self.sim.schedule(next_t, "SEND_PROBE", {"sender_id": self.id})

    def on_send_probe(self, now: float) -> None:
        if not self.is_active:
            return
        test_rate = self._active_test_rate()
        self.epoch_probes_sent += 1
        self.sim.schedule(
            now + ACCESS_DELAY_S + CORE_DELAY_S,
            "PROBE_FWD_ARRIVE",
            {"sender_id": self.id, "probe_id": self.epoch_probes_sent, "tx_time": now},
        )
        self._schedule_next_probe(now, test_rate)

    def on_probe_return_rx(self, rtt_sample: float, now: float) -> None:
        if not self.is_active:
            return
        self.srtt_s = 0.875 * self.srtt_s + 0.125 * rtt_sample
        self.credit_bytes += CREDIT_PER_PROBE
        if self.symmetric_overshoot and self.m_plus >= 0.05 and self.m_minus <= 0.05:
            # Models transient credit over-issuance when m+ is high and m- is low
            self.credit_bytes += 0.10 * CREDIT_PER_PROBE
        self._drain_data_credits(now)

    def _drain_data_credits(self, now: float) -> None:
        while self.is_active and self.credit_bytes >= DATA_BYTES:
            if (
                self.flow_bytes is not None
                and self.bytes_queued_or_sent >= self.flow_bytes
            ):
                break
            self.credit_bytes -= DATA_BYTES
            self.bytes_queued_or_sent += DATA_BYTES
            self.sim.schedule(
                now + ACCESS_DELAY_S + CORE_DELAY_S,
                "DATA_FWD_ARRIVE",
                {"sender_id": self.id, "size_bytes": DATA_BYTES, "tx_time": now},
            )

    def _utility(self, rate_mbps: float, loss_ratio: float) -> float:
        r_safe = max(rate_mbps, 1e-3)
        return (r_safe**self.w) - self.b * loss_ratio * r_safe

    def on_scp_half_epoch(self, now: float) -> None:
        if not self.is_active or now >= self.sim.sim_duration:
            return

        sent = max(1, self.epoch_probes_sent)
        loss_ratio = min(1.0, self.epoch_probes_lost / sent)
        test_rate_mbps = self._active_test_rate() / 1e6
        u_val = self._utility(test_rate_mbps, loss_ratio)

        if self.epoch_phase == 0:
            self.u1 = u_val
            self.epoch_phase = 1
        else:
            r_c_mbps = max(self.rate_bps / 1e6, 1e-3)
            grad = (self.u1 - u_val) / (2.0 * self.epsilon * r_c_mbps)
            step = self.eta * (
                1.0 + 4.0 * self.m_plus if self.protocol == "scp_momentum" else 1.0
            )
            new_rate_bps = max(
                self.min_rate_bps,
                min(self.max_rate_bps, (r_c_mbps + step * grad) * 1e6),
            )
            self.rate_bps = new_rate_bps
            self.rate_history.append((now, self.rate_bps))

            if self.protocol == "scp_momentum":
                if loss_ratio == 0.0:
                    self.w = min(self.w_max, self.w + self.m_plus)
                    self.b = max(self.b_min, self.b - self.m_plus)
                else:
                    self.w = max(self.w_min, self.w - self.m_minus)
                    self.b = min(self.b_max, self.b + self.m_minus)

            self.epoch_phase = 0

        self.half_epoch_start = now
        self.epoch_probes_sent = 0
        self.epoch_probes_lost = 0
        self._schedule_next_probe(now, self._active_test_rate())
        self.sim.schedule(
            now + (EPOCH_S / 2.0), "SCP_HALF_EPOCH", {"sender_id": self.id}
        )

    def _schedule_aimd_packet(self, now: float) -> None:
        if not self.is_active or now >= self.sim.sim_duration:
            return
        pacing_rate_bps = max(
            self.min_rate_bps, (self.cwnd_bytes * 8.0) / max(self.srtt_s, 1e-6)
        )
        self.rate_bps = min(self.max_rate_bps, pacing_rate_bps)
        interval_s = (DATA_BYTES * 8.0) / self.rate_bps
        self.sim.schedule(
            max(now + 1e-7, now + interval_s), "AIMD_SEND", {"sender_id": self.id}
        )

    def on_aimd_send(self, now: float) -> None:
        if not self.is_active:
            return
        if self.flow_bytes is None or self.bytes_queued_or_sent < self.flow_bytes:
            self.bytes_queued_or_sent += DATA_BYTES
            self.sim.schedule(
                now + ACCESS_DELAY_S + CORE_DELAY_S,
                "DATA_FWD_ARRIVE",
                {"sender_id": self.id, "size_bytes": DATA_BYTES, "tx_time": now},
            )
        self._schedule_aimd_packet(now)

    def on_data_drop(self, now: float) -> None:
        if self.protocol == "aimd":
            self.cwnd_bytes = max(2.0 * DATA_BYTES, 0.5 * self.cwnd_bytes)
            self.rate_bps = max(
                self.min_rate_bps, (self.cwnd_bytes * 8.0) / max(self.srtt_s, 1e-6)
            )
            self.rate_history.append((now, self.rate_bps))

    def _schedule_vivace_probe(self, now: float, test_rate_bps: float) -> None:
        if not self.is_active or now >= self.sim.sim_duration:
            return
        interval_s = (DATA_BYTES * 8.0) / max(test_rate_bps, 1.0)
        next_t = now + interval_s
        if next_t < self.vivace_half_start + (EPOCH_S / 2.0):
            self.sim.schedule(next_t, "VIVACE_SEND", {"sender_id": self.id})

    def on_vivace_send(self, now: float) -> None:
        if not self.is_active:
            return
        if self.flow_bytes is None or self.bytes_queued_or_sent < self.flow_bytes:
            self.epoch_data_sent += 1
            self.bytes_queued_or_sent += DATA_BYTES
            self.sim.schedule(
                now + ACCESS_DELAY_S + CORE_DELAY_S,
                "DATA_FWD_ARRIVE",
                {"sender_id": self.id, "size_bytes": DATA_BYTES, "tx_time": now},
            )
        factor = (
            (1.0 + self.epsilon) if self.vivace_phase == 0 else (1.0 - self.epsilon)
        )
        self._schedule_vivace_probe(now, self.rate_bps * factor)

    def on_vivace_half_epoch(self, now: float) -> None:
        if not self.is_active or now >= self.sim.sim_duration:
            return
        sent = max(1, self.epoch_data_sent)
        loss = min(1.0, self.epoch_data_lost / sent)
        avg_rtt = float(np.mean(self.rtt_samples)) if self.rtt_samples else self.srtt_s
        rtt_grad = (avg_rtt - self.prev_avg_rtt_s) / max(self.prev_avg_rtt_s, 1e-9)
        self.prev_avg_rtt_s = avg_rtt
        self.rtt_samples.clear()

        factor = (
            (1.0 + self.epsilon) if self.vivace_phase == 0 else (1.0 - self.epsilon)
        )
        r_mbps = max((self.rate_bps * factor) / 1e6, 1e-3)
        util = (r_mbps**0.92) - 8.0 * loss * r_mbps - 1.5 * max(0.0, rtt_grad) * r_mbps

        if self.vivace_phase == 0:
            self.vivace_u_high = util
            self.vivace_phase = 1
        else:
            r_c_mbps = max(self.rate_bps / 1e6, 1e-3)
            grad = (self.vivace_u_high - util) / (2.0 * self.epsilon * r_c_mbps)
            self.rate_bps = max(
                self.min_rate_bps,
                min(self.max_rate_bps, (r_c_mbps + 0.85 * grad) * 1e6),
            )
            self.rate_history.append((now, self.rate_bps))
            self.vivace_phase = 0

        self.vivace_half_start = now
        self.epoch_data_sent = 0
        self.epoch_data_lost = 0
        next_factor = (
            (1.0 + self.epsilon) if self.vivace_phase == 0 else (1.0 - self.epsilon)
        )
        self._schedule_vivace_probe(now, self.rate_bps * next_factor)
        self.sim.schedule(
            now + (EPOCH_S / 2.0), "VIVACE_HALF_EPOCH", {"sender_id": self.id}
        )

    def on_data_ack(self, size_bytes: int, rtt_sample: float, now: float) -> None:
        if not self.is_active:
            return
        self.bytes_acked += size_bytes
        self.ack_history.append((now, size_bytes))
        self.srtt_s = 0.875 * self.srtt_s + 0.125 * rtt_sample
        self.rtt_samples.append(rtt_sample)

        if self.protocol == "aimd":
            inc = (DATA_BYTES * DATA_BYTES) / max(self.cwnd_bytes, float(DATA_BYTES))
            self.cwnd_bytes = min(2 * 1024 * 1024, self.cwnd_bytes + inc)

        if self.flow_bytes is not None and self.bytes_acked >= self.flow_bytes:
            self.completed_time = now


class Simulation:
    def __init__(
        self,
        sim_duration: float,
        seed: int = 42,
        data_buf_override_kb: Optional[float] = None,
    ):
        self.sim_duration = sim_duration
        self.seed = seed
        self.rng = random.Random(seed)
        self.now = 0.0
        self._seq = 0
        self._heap: List[Event] = []
        self.fabric = DumbbellSwitchFabric(
            self, data_buf_override_kb=data_buf_override_kb
        )
        self.senders: Dict[int, Sender] = {}

    def schedule(self, time: float, kind: str, payload: Optional[dict] = None) -> None:
        self._seq += 1
        heapq.heappush(
            self._heap,
            Event(time=time, seq=self._seq, kind=kind, payload=payload or {}),
        )

    def add_sender(self, sender: Sender) -> None:
        self.senders[sender.id] = sender
        sender.start()

    def run(self) -> None:
        while self._heap:
            ev = heapq.heappop(self._heap)
            if ev.time > self.sim_duration:
                break
            self.now = ev.time
            p = ev.payload
            k = ev.kind
            if k == "FLOW_START":
                self.senders[p["sender_id"]].on_flow_start(self.now)
            elif k == "SEND_PROBE":
                self.senders[p["sender_id"]].on_send_probe(self.now)
            elif k == "PROBE_FWD_ARRIVE":
                self.fabric.submit_forward_probe(
                    p["sender_id"], p["probe_id"], self.now
                )
            elif k == "PROBE_FWD_DONE":
                self.fabric.on_probe_fwd_done(
                    p["sender_id"], p["probe_id"], p["tx_time"], self.now
                )
            elif k == "PROBE_RETURN_RX":
                self.senders[p["sender_id"]].on_probe_return_rx(
                    p["rtt_sample"], self.now
                )
            elif k == "DATA_FWD_ARRIVE":
                self.fabric.submit_data_packet(
                    p["sender_id"], p["size_bytes"], self.now
                )
            elif k == "DATA_DELIVERED":
                self.fabric.on_data_delivered(
                    p["sender_id"], p["size_bytes"], p["tx_time"], self.now
                )
            elif k == "DATA_ACK":
                self.senders[p["sender_id"]].on_data_ack(
                    p["size_bytes"], p["rtt_sample"], self.now
                )
            elif k == "SCP_HALF_EPOCH":
                self.senders[p["sender_id"]].on_scp_half_epoch(self.now)
            elif k == "AIMD_SEND":
                self.senders[p["sender_id"]].on_aimd_send(self.now)
            elif k == "VIVACE_SEND":
                self.senders[p["sender_id"]].on_vivace_send(self.now)
            elif k == "VIVACE_HALF_EPOCH":
                self.senders[p["sender_id"]].on_vivace_half_epoch(self.now)
        self.fabric.finalize_metrics(self.sim_duration)
