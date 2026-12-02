"""Acceptance tests for the drill-clock speed multiplier (1x / 2x / 4x).

The lab keeps every timing domain on ``DrillClock`` (lab milliseconds):
transaction timeouts, the upstream's scheduled OFFER delay, countdowns,
latency and event timestamps.  Switching rate while requests are in flight
must keep absolute lab due moments unchanged and only shrink the real wait.

These tests run the real engine over loopback UDP exactly like the rest of
the suite; no mocks.  Run with::

    python3 -m unittest discover -s tests -v
"""

from __future__ import annotations

import json
import sys
import threading
import time
import unittest
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from dhcplab.engine import DrillClock, Engine, format_lab_clock  # noqa: E402
from dhcplab.server import Handler, load_config  # noqa: E402

CONFIG = ROOT / "config" / "lab.json"


class DrillClockTests(unittest.TestCase):
    def test_clock_runs_at_one_x_by_default(self):
        clock = DrillClock()
        self.assertEqual(clock.speed, 1)
        t0 = clock.now_ms()
        time.sleep(0.12)
        advanced = clock.now_ms() - t0
        self.assertGreaterEqual(advanced, 100)
        self.assertLess(advanced, 400)

    def test_switch_is_continuous_and_rate_applies_after(self):
        clock = DrillClock(1)
        time.sleep(0.2)
        before_switch = clock.now_ms()
        clock.set_speed(4)
        at_switch = clock.now_ms()
        # No jump at the rate-change instant.
        self.assertAlmostEqual(at_switch, before_switch, delta=40)
        time.sleep(0.2)
        advanced = clock.now_ms() - at_switch
        # 0.2 real seconds at 4x == ~800 lab ms.
        self.assertGreater(advanced, 650)
        self.assertLess(advanced, 1050)
        # Switching back to 1x keeps the accumulated lab time.
        clock.set_speed(1)
        at_back = clock.now_ms()
        time.sleep(0.1)
        self.assertGreaterEqual(clock.now_ms() - at_back, 80)

    def test_reset_returns_to_zero_and_one_x(self):
        clock = DrillClock(4)
        time.sleep(0.1)
        self.assertGreater(clock.now_ms(), 200)
        clock.reset()
        self.assertEqual(clock.speed, 1)
        self.assertLess(clock.now_ms(), 20)

    def test_format_lab_clock(self):
        self.assertEqual(format_lab_clock(0), "00:00:00.000")
        self.assertEqual(format_lab_clock(1), "00:00:00.001")
        self.assertEqual(format_lab_clock(1234), "00:00:01.234")
        self.assertEqual(format_lab_clock(3_661_500), "01:01:01.500")


class SpeedEngineTests(unittest.TestCase):
    def setUp(self):
        self.engine = Engine(load_config(str(CONFIG)))
        self.engine.start()

    def tearDown(self):
        self.engine.stop()

    def _snapshot_txn(self, txn_id: str) -> dict:
        snap = self.engine.snapshot()
        return next(t for t in snap["transactions"] if t["id"] == txn_id)

    def _wait_state(self, txn_id: str, state: str, timeout: float = 4.0) -> dict:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            txn = self._snapshot_txn(txn_id)
            if txn["state"] == state:
                return txn
            time.sleep(0.01)
        raise AssertionError(f"txn {txn_id} never reached {state}; last={txn!r}")

    def test_snapshot_exposes_speed_and_lab_clock(self):
        snap = self.engine.snapshot()
        self.assertEqual(snap["speed"], 1)
        self.assertEqual(snap["speeds"], [1, 2, 4])
        self.assertIn("lab_now_ms", snap)
        self.assertEqual(snap["clock_label"], format_lab_clock(snap["lab_now_ms"]))
        self.engine.set_speed({"speed": 4})
        snap = self.engine.snapshot()
        self.assertEqual(snap["speed"], 4)

    def test_speed_rejects_unsupported_values(self):
        for bad in (0, 3, 5, "4", True, None):
            with self.assertRaises(ValueError):
                self.engine.set_speed({"speed": bad})

    def test_one_x_timeout_keeps_real_duration(self):
        # Upstream delay far beyond the timeout so the transaction times out.
        self.engine.set_delay({"upstream": "A", "delay_ms": 10000})
        started = time.monotonic()
        result = self.engine.submit_request(
            {"xid": "7001", "client_id": "speed-1x-to", "networks": ["LAN1"], "timeout_ms": 700}
        )
        txn_id = result["txns"][0]
        self._wait_state(txn_id, "timeout", timeout=3.0)
        real_elapsed = time.monotonic() - started
        self.assertGreaterEqual(real_elapsed, 0.6)
        self.assertLess(real_elapsed, 1.6)
        txn = self.engine.txns[txn_id]
        lab_span = txn["completed_ms"] - txn["created_ms"]
        self.assertGreaterEqual(lab_span, 650)
        self.assertLessEqual(lab_span, 1000)

    def test_four_x_shortens_timeout_real_wait(self):
        self.engine.set_speed({"speed": 4})
        self.engine.set_delay({"upstream": "A", "delay_ms": 10000})
        started = time.monotonic()
        result = self.engine.submit_request(
            {"xid": "7004", "client_id": "speed-4x-to", "networks": ["LAN1"], "timeout_ms": 1000}
        )
        txn_id = result["txns"][0]
        self._wait_state(txn_id, "timeout", timeout=3.0)
        real_elapsed = time.monotonic() - started
        # 1000 lab ms at 4x is ~250 real ms; scheduler slack is generous.
        self.assertLess(real_elapsed, 0.9)
        self.assertGreater(real_elapsed, 0.15)
        # The recorded drill duration still equals the configured timeout.
        txn = self.engine.txns[txn_id]
        lab_span = txn["completed_ms"] - txn["created_ms"]
        self.assertGreaterEqual(lab_span, 900)
        self.assertLessEqual(lab_span, 1300)

    def test_switch_midflight_preserves_lab_deadline_and_offer_still_fires(self):
        # Timeout wins (800 lab ms); the upstream reservation is later
        # (2000 lab ms) and must still be sent on its lab schedule.
        self.engine.set_delay({"upstream": "A", "delay_ms": 2000})
        result = self.engine.submit_request(
            {"xid": "7007", "client_id": "speed-mid", "networks": ["LAN1"], "timeout_ms": 800}
        )
        txn_id = result["txns"][0]
        txn_before = self.engine.txns[txn_id]
        deadline_lab = txn_before["deadline_ms"]
        created_lab = txn_before["created_ms"]

        # Let ~250 lab ms elapse at 1x, then switch to 4x while in flight.
        time.sleep(0.25)
        switch_wall = time.monotonic()
        switched = self.engine.set_speed({"speed": 4})
        self.assertTrue(switched["changed"])
        # The absolute lab deadline is unchanged by the rate switch.
        self.assertEqual(self.engine.txns[txn_id]["deadline_ms"], deadline_lab)
        snap = self.engine.snapshot()
        self.assertEqual(snap["speed"], 4)
        pending_txn = next(t for t in snap["transactions"] if t["id"] == txn_id)
        self.assertEqual(pending_txn["state"], "pending")
        remaining_lab = pending_txn["remaining_ms"]
        self.assertGreater(remaining_lab, 450)
        self.assertLess(remaining_lab, 750)

        self._wait_state(txn_id, "timeout", timeout=3.0)
        # After the switch only ~550 lab ms remain, worth ~140 real ms at 4x;
        # the whole post-switch wait must be far shorter than 800 real ms.
        self.assertLess(time.monotonic() - switch_wall, 1.0)
        txn = self.engine.txns[txn_id]
        lab_span = txn["completed_ms"] - created_lab
        self.assertGreaterEqual(lab_span, 700)
        self.assertLessEqual(lab_span, 1100)

        # The pre-existing OFFER reservation still fires at its lab due and is
        # dropped as late by the relay (transaction already ended).
        deadline = time.monotonic() + 4.0
        while time.monotonic() < deadline:
            if self.engine.txns[txn_id]["late_discards"] >= 1:
                break
            time.sleep(0.02)
        self.assertGreaterEqual(self.engine.txns[txn_id]["late_discards"], 1)
        lan1 = next(n for n in self.engine.snapshot()["networks"] if n["id"] == "LAN1")
        self.assertEqual(lan1["stats"]["timed_out"], 1)
        self.assertGreaterEqual(lan1["stats"]["late_dropped"], 1)
        # The server really did send the reserved OFFER.
        self.assertGreaterEqual(self.engine.upstreams["A"].stats["offered"], 1)

    def test_offer_first_at_four_x_cancels_timeout(self):
        self.engine.set_speed({"speed": 4})
        self.engine.set_delay({"upstream": "A", "delay_ms": 500})
        result = self.engine.submit_request(
            {"xid": "7009", "client_id": "speed-offer", "networks": ["LAN1"], "timeout_ms": 5000}
        )
        txn_id = result["txns"][0]
        txn = self._wait_state(txn_id, "offered", timeout=3.0)
        self.assertEqual(txn["state"], "offered")
        # Latency is measured on the drill clock and stays near the configured
        # 500 lab ms even though real elapsed time is ~1/4.
        self.assertGreaterEqual(txn["latency_ms"], 450)
        self.assertLess(txn["latency_ms"], 1100)
        # Give the cancelled timeout ample wall time to (not) fire.
        time.sleep(0.6)
        self.assertEqual(self.engine.txns[txn_id]["state"], "offered")
        lan1 = next(n for n in self.engine.snapshot()["networks"] if n["id"] == "LAN1")
        self.assertEqual(lan1["stats"]["timed_out"], 0)
        self.assertEqual(lan1["stats"]["offered"], 1)

    def test_reset_restores_one_x_and_cancels_previous_round(self):
        self.engine.set_speed({"speed": 4})
        self.engine.set_delay({"upstream": "A", "delay_ms": 2500})
        self.engine.set_delay({"upstream": "B", "delay_ms": 2500})
        r1 = self.engine.submit_request(
            {"xid": "8001", "client_id": "reset-a", "networks": ["LAN1"], "timeout_ms": 9000}
        )
        r2 = self.engine.submit_request(
            {"xid": "8002", "client_id": "reset-b", "networks": ["LAN2"], "timeout_ms": 9000}
        )
        self.assertEqual(self.engine.snapshot()["pending"], 2)
        # Let the DISCOVERs traverse the real loopback chain so the upstream
        # has already made the two OFFER reservations this round.
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline and len(self.engine._timer_heap) < 4:
            time.sleep(0.01)
        self.assertGreaterEqual(len(self.engine._timer_heap), 4)

        reset = self.engine.reset()
        self.assertEqual(reset["speed"], 1)
        self.assertEqual(self.engine._timer_heap, [])
        snap = self.engine.snapshot()
        self.assertEqual(snap["speed"], 1)
        self.assertEqual(snap["lab_now_ms"], 0)
        self.assertEqual(snap["transactions"], [])
        self.assertEqual(snap["pending"], 0)
        # Only the reset event survives; the old round's events are gone.
        self.assertEqual(len(snap["events"]), 1)
        self.assertEqual(snap["events"][0]["kind"], "reset")
        self.assertEqual(self.engine.clock.speed, 1)

        # Wait well past the old reservations' lab due (they were scheduled
        # for ~2500 lab ms into the previous round).  They must not fire.
        time.sleep(1.2)
        snap = self.engine.snapshot()
        self.assertEqual(snap["transactions"], [])
        self.assertEqual(len(snap["events"]), 1)
        self.assertEqual(snap["events"][0]["kind"], "reset")
        self.assertEqual(self.engine.upstreams["A"].stats["offered"], 0)
        self.assertEqual(self.engine.upstreams["B"].stats["offered"], 0)
        for net_id in ("LAN1", "LAN2"):
            net = self.engine.networks[net_id]
            self.assertEqual(net.stats["late_dropped"], 0, net_id)
            self.assertEqual(net.stats["timed_out"], 0, net_id)

        # The new round works at 1x with the config's original 400ms delay.
        result = self.engine.submit_request(
            {"xid": "8003", "client_id": "after-reset", "networks": ["LAN1"]}
        )
        txn_id = result["txns"][0]
        txn = self._wait_state(txn_id, "offered", timeout=4.0)
        self.assertEqual(txn["state"], "offered")
        self.assertGreaterEqual(txn["latency_ms"], 350)
        self.assertLess(txn["latency_ms"], 1200)
        self.assertEqual(self.engine.upstreams["A"].delay_ms, 400)
        self.assertEqual(self.engine.networks["LAN1"].upstream_id, "A")


class SpeedHTTPTests(unittest.TestCase):
    """The /api/speed route is wired through the real HTTP server."""

    @classmethod
    def setUpClass(cls):
        cls.engine = Engine(load_config(str(CONFIG)))
        cls.engine.start()
        handler_cls = type("BoundHandler", (Handler,), {"engine": cls.engine})
        cls.httpd = ThreadingHTTPServer(("127.0.0.1", 0), handler_cls)
        cls.httpd.daemon_threads = True
        cls.port = cls.httpd.server_address[1]
        cls.thread = threading.Thread(target=cls.httpd.serve_forever, daemon=True)
        cls.thread.start()
        cls.base = f"http://127.0.0.1:{cls.port}"

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.httpd.server_close()
        cls.engine.stop()

    def post(self, path, payload):
        req = urllib.request.Request(
            self.base + path,
            data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=10) as resp:
            return json.loads(resp.read())

    def get(self, path):
        with urllib.request.urlopen(self.base + path, timeout=10) as resp:
            return json.loads(resp.read())

    def test_speed_route_and_validation(self):
        s = self.get("/api/state")
        self.assertEqual(s["speed"], 1)
        r = self.post("/api/speed", {"speed": 4})
        self.assertEqual(r["speed"], 4)
        self.assertTrue(r["changed"])
        self.assertEqual(self.get("/api/state")["speed"], 4)
        with self.assertRaises(urllib.error.HTTPError) as ctx:
            self.post("/api/speed", {"speed": 3})
        self.assertEqual(ctx.exception.code, 400)
        self.post("/api/reset", {})
        self.assertEqual(self.get("/api/state")["speed"], 1)


if __name__ == "__main__":
    unittest.main()
