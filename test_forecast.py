#!/usr/bin/env python3
"""Unit and tiny-simulator verification tests for ForeCastVM Stage 1."""

from __future__ import annotations

import csv
import os
import subprocess
import tempfile
import unittest
from pathlib import Path

import numpy as np

from deps import resolve_java_dependencies
from forecast import (
    LOOKBACK,
    NumpyLSTM,
    build_causal_series,
    build_split_windows,
    compute_split_boundaries,
    fit_train_scaler,
    load_and_validate_trace,
    load_checkpoint,
    save_checkpoint,
)
from predict import predict_from_series
from run import compile_simulator


def write_trace_csv(path: Path, rows: list[list[object]], header: list[str] | None = None) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(header if header is not None else ["tick", "vm_id", "cpu_fraction"])
        w.writerows(rows)


class TestDataValidationAndCausality(unittest.TestCase):
    def test_bad_fixtures_fail_clearly(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)

            bad_header = tdir / "bad_header.csv"
            write_trace_csv(bad_header, [[0, 0, 0.1]], header=["t", "vm", "cpu"])
            with self.assertRaises(ValueError):
                load_and_validate_trace(bad_header)

            dup_key = tdir / "dup.csv"
            write_trace_csv(dup_key, [[0, 0, 0.1], [0, 0, 0.2]])
            with self.assertRaises(ValueError):
                load_and_validate_trace(dup_key)

            out_of_bounds = tdir / "oob.csv"
            write_trace_csv(out_of_bounds, [[0, 0, 1.25]])
            with self.assertRaises(ValueError):
                load_and_validate_trace(out_of_bounds)

            neg_tick = tdir / "neg.csv"
            write_trace_csv(neg_tick, [[-1, 0, 0.2]])
            with self.assertRaises(ValueError):
                load_and_validate_trace(neg_tick)

    def test_causal_forward_fill_and_train_only_scaler(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            # 30 ticks, 1 VM; tick 0 missing (never backward-filled), tick 5 missing (forward-filled from tick 4),
            # tick 25 missing (must NOT invent target label at tick 25)
            rows = []
            for t in range(30):
                if t in (0, 5, 25):
                    rows.append([t, 0, ""])
                elif t < 20:
                    rows.append([t, 0, f"{0.10 + 0.01 * t:.4f}"])
                else:
                    # Extreme values in val/test splits must NOT shift train-only scaler
                    rows.append([t, 0, "0.9900"])
            p = tdir / "causal.csv"
            write_trace_csv(p, rows)

            vm_ids, num_ticks, obs = load_and_validate_trace(p)
            raw_s, causal_s, _ = build_causal_series(vm_ids, num_ticks, obs)

            # Tick 0 has no prior value -> must remain None (no backward fill)
            self.assertIsNone(causal_s[0][0])
            # Tick 5 causally forward-filled from tick 4 (0.14)
            self.assertAlmostEqual(causal_s[0][5], 0.14, places=6)
            # Tick 25 target truth remains None
            self.assertIsNone(raw_s[0][25])

            train_end, val_end = compute_split_boundaries(num_ticks)
            offset, scale = fit_train_scaler(vm_ids, raw_s, train_end)
            # Train ticks 0..18 have max 0.28, min 0.11 -> 0.99 in ticks 20..29 must not leak
            self.assertLess(offset + scale, 0.30)

            _, _, test_keys, _, excl_test = build_split_windows(
                vm_ids, raw_s, causal_s, val_end, num_ticks, offset, scale
            )
            excluded_ticks = {e["tick"] for e in excl_test}
            self.assertIn(25, excluded_ticks)
            self.assertNotIn(25, set(test_keys[:, 0].tolist()))


class TestNumpyLSTMAndCheckpoints(unittest.TestCase):
    def test_bptt_numerical_gradients(self) -> None:
        model = NumpyLSTM(lookback=LOOKBACK, hidden_size=4, seed=2026)
        rng = np.random.default_rng(7)
        x = rng.uniform(0.0, 1.0, size=(3, LOOKBACK))
        y = rng.uniform(0.0, 1.0, size=(3,))

        y_hat, cache = model.forward(x)
        loss, grads = model.backward(y_hat, y, cache)
        self.assertTrue(np.isfinite(loss))

        eps = 1e-6
        for name, param in model.params.items():
            it = np.nditer(param, flags=["multi_index"], op_flags=["readwrite"])
            checked = 0
            while not it.finished and checked < 8:
                idx = it.multi_index
                orig = float(param[idx])
                param[idx] = orig + eps
                lp = float(np.mean((model.predict(x) - y) ** 2))
                param[idx] = orig - eps
                lm = float(np.mean((model.predict(x) - y) ** 2))
                param[idx] = orig
                num_grad = (lp - lm) / (2.0 * eps)
                self.assertAlmostEqual(
                    float(grads[name][idx]),
                    num_grad,
                    places=5,
                    msg=f"Gradient mismatch on {name}{idx}",
                )
                checked += 1
                it.iternext()

    def test_residual_bptt_gradients_and_checkpoint(self) -> None:
        model = NumpyLSTM(lookback=LOOKBACK, hidden_size=4, seed=2026, residual=True)
        rng = np.random.default_rng(11)
        x = rng.uniform(0.0, 1.0, size=(3, LOOKBACK))
        y = rng.uniform(0.0, 1.0, size=(3,))

        y_hat, cache = model.forward(x)
        loss, grads = model.backward(y_hat, y, cache)
        self.assertTrue(np.isfinite(loss))

        eps = 1e-6
        for name, param in model.params.items():
            idx = (0,) if param.ndim == 1 else (0, 0)
            orig = float(param[idx])
            param[idx] = orig + eps
            lp = float(np.mean((model.predict(x) - y) ** 2))
            param[idx] = orig - eps
            lm = float(np.mean((model.predict(x) - y) ** 2))
            param[idx] = orig
            num_grad = (lp - lm) / (2.0 * eps)
            self.assertAlmostEqual(float(grads[name][idx]), num_grad, places=5)

        with tempfile.TemporaryDirectory() as tmp:
            ckpt = Path(tmp) / "res_lstm.npz"
            save_checkpoint(ckpt, model, scaler_offset=0.0, scaler_scale=1.0)
            reloaded, _, _ = load_checkpoint(ckpt)
            self.assertTrue(reloaded.residual)
            np.testing.assert_allclose(reloaded.predict(x), model.predict(x), atol=1e-12)

    def test_checkpoint_roundtrip_and_predict_cli(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ckpt = Path(tmp) / "lstm.npz"
            model = NumpyLSTM(lookback=LOOKBACK, hidden_size=8, seed=2026)
            save_checkpoint(ckpt, model, scaler_offset=0.05, scaler_scale=0.80)

            reloaded, off, sc = load_checkpoint(ckpt)
            self.assertAlmostEqual(off, 0.05)
            self.assertAlmostEqual(sc, 0.80)

            series = [0.1, 0.12, 0.15, 0.2, 0.22, 0.25, 0.3, 0.28, 0.26, 0.24, 0.22, 0.21, 0.23, 0.25]
            p1 = predict_from_series(ckpt, series)
            # Only the most recent 12 values are used
            p2 = predict_from_series(ckpt, series[-12:])
            self.assertAlmostEqual(p1, p2, places=9)

            x_scaled = ((np.asarray(series[-12:]) - off) / sc)[np.newaxis, :]
            direct = float(np.clip(reloaded.predict(x_scaled)[0] * sc + off, 0.0, 1.0))
            self.assertAlmostEqual(p1, direct, places=9)


class TestCloudSimTinyTrace(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.jars_dir = Path(".cache/jars")
        ecj, cp_jars = resolve_java_dependencies(cls.jars_dir)
        cls.build_dir = Path("simulator/build")
        compile_simulator(ecj, cp_jars, cls.build_dir)

    def _run_sim(
        self,
        forecast_csv: Path,
        out_dir: Path,
        stress: float = 1.0,
        extra_args: list[str] | None = None,
    ) -> list[dict[str, str]]:
        cp = os.pathsep.join([str(self.build_dir), str(self.jars_dir / "*")])
        cmd = [
            "java",
            "-cp",
            cp,
            "forecastvm.Simulator",
            "--forecast",
            str(forecast_csv),
            "--out",
            str(out_dir),
            "--stress",
            str(stress),
        ]
        if extra_args:
            cmd.extend(extra_args)
        res = subprocess.run(cmd, capture_output=True, text=True, check=False)
        self.assertEqual(res.returncode, 0, msg=f"Simulator failed:\n{res.stdout}\n{res.stderr}")
        with (out_dir / "decisions.csv").open("r", newline="", encoding="utf-8") as f:
            return list(csv.DictReader(f))

    def test_tiny_trace_fit_overload_migration_and_no_actual_leakage(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            # 2 ticks (10, 11), 3 VMs:
            # - VM 2 has zero actual work at tick 10 (must leave finish_time_s blank)
            # - Between tick 10 and 11, VM 0 & VM 1 forecast spike triggers host contention & placement change
            f1 = tdir / "tiny_a.csv"
            rows_a = [
                ["tick", "vm_id", "observed_cpu", "forecast_cpu", "actual_cpu"],
                [10, 0, "0.950000", "0.950000", "0.950000"],
                [10, 1, "0.950000", "0.950000", "0.950000"],
                [10, 2, "0.000000", "0.000000", "0.000000"],
                [11, 0, "0.100000", "0.100000", "0.900000"],
                [11, 1, "0.950000", "0.950000", "0.950000"],
                [11, 2, "0.950000", "0.950000", "0.950000"],
            ]
            with f1.open("w", newline="", encoding="utf-8") as f:
                csv.writer(f, lineterminator="\n").writerows(rows_a)

            # Identical observed/forecast, mutated actual_cpu -> planned_host MUST NOT change
            f2 = tdir / "tiny_b.csv"
            rows_b = [list(r) for r in rows_a]
            for r in rows_b[1:]:
                r[4] = "0.123456"
            with f2.open("w", newline="", encoding="utf-8") as f:
                csv.writer(f, lineterminator="\n").writerows(rows_b)

            dec_a = self._run_sim(f1, tdir / "out_a", stress=1.0)
            dec_b = self._run_sim(f2, tdir / "out_b", stress=1.0)

            self.assertEqual(len(dec_a), len(dec_b))
            for ra, rb in zip(dec_a, dec_b):
                self.assertEqual(ra["policy"], rb["policy"])
                self.assertEqual(ra["tick"], rb["tick"])
                self.assertEqual(ra["vm_id"], rb["vm_id"])
                self.assertEqual(
                    ra["planned_host"],
                    rb["planned_host"],
                    msg="actual_cpu leaked into planned_host!",
                )
                self.assertEqual(ra["planned_host"], ra["actual_host"])

            # Verify zero-work VM 2 at tick 10 has blank finish_time_s and sla_met
            zero_rows = [r for r in dec_a if r["tick"] == "10" and r["vm_id"] == "2"]
            self.assertEqual(len(zero_rows), 4)
            for zr in zero_rows:
                self.assertEqual(zr["work_mi"], "0")
                self.assertEqual(zr["finish_time_s"], "")
                self.assertEqual(zr["sla_met"], "")

            # Verify no migrations at first tick 10
            t10_migs = [int(r["migrated"]) for r in dec_a if r["tick"] == "10"]
            self.assertEqual(sum(t10_migs), 0)

            # Verify overload contention on FIRST_FIT at tick 10: VMs 0 and 1 both land on host 0 (budget 1800)
            # Realized load = 1900 > 1800 -> effective MIPS = 1000 * (1800/1900) < 1000 -> finish_time > 300 -> SLA miss
            ff_t10 = [r for r in dec_a if r["policy"] == "FIRST_FIT" and r["tick"] == "10" and r["vm_id"] in ("0", "1")]
            for r in ff_t10:
                self.assertEqual(r["actual_host"], "0")
                self.assertLess(float(r["effective_vm_mips"]), 1000.0)
                self.assertEqual(r["sla_met"], "0")

    def test_hysteresis_and_predictive_da_no_leakage(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            f1 = tdir / "da_a.csv"
            f2 = tdir / "da_b.csv"
            rows_a = [
                ["tick", "vm_id", "observed_cpu", "forecast_cpu", "actual_cpu"],
                [0, 0, "0.900000", "0.900000", "0.900000"],
                [0, 1, "0.900000", "0.900000", "0.900000"],
                [0, 2, "0.200000", "0.200000", "0.200000"],
                [1, 0, "0.300000", "0.300000", "0.300000"],
                [1, 1, "0.300000", "0.300000", "0.300000"],
                [1, 2, "0.200000", "0.200000", "0.200000"],
            ]
            rows_b = [list(r) for r in rows_a]
            for r in rows_b[1:]:
                r[4] = "0.777777"
            with f1.open("w", newline="", encoding="utf-8") as f:
                csv.writer(f, lineterminator="\n").writerows(rows_a)
            with f2.open("w", newline="", encoding="utf-8") as f:
                csv.writer(f, lineterminator="\n").writerows(rows_b)

            dec_a = self._run_sim(
                f1, tdir / "out_a", stress=1.0, extra_args=["--hysteresis", "0.80", "--include-da"]
            )
            dec_b = self._run_sim(
                f2, tdir / "out_b", stress=1.0, extra_args=["--hysteresis", "0.80", "--include-da"]
            )
            da_a = [r for r in dec_a if r["policy"] == "PREDICTIVE_DA"]
            da_b = [r for r in dec_b if r["policy"] == "PREDICTIVE_DA"]
            self.assertEqual(len(da_a), 6)
            for ra, rb in zip(da_a, da_b):
                self.assertEqual(ra["planned_host"], rb["planned_host"])
                self.assertEqual(ra["planned_host"], ra["actual_host"])


if __name__ == "__main__":
    unittest.main()
