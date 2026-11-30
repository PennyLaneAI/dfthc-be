# Copyright 2026 Xanadu Quantum Technologies Inc.

# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at

#     http://www.apache.org/licenses/LICENSE-2.0

# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Cost of counting the walk with ``qp.estimate`` instead of compiling it: ``docs/estimate.json``.

Usage, from the repository root::

    PYTHONPATH=src .venv/bin/python scripts/estimate_timing.py [--out docs/estimate.json]

The counterpart of the compile timings in ``docs/resources.json`` (``scripts/resource_report.py``)
and ``docs/scaling.json`` (``scripts/scaling_sweep.py``), which compile each program with
``compiled_resources`` (``qp.qjit`` + ``qp.decompose`` + ``qp.analyze``). Here the same programs,
on the same stack and pins, are counted with ``estimated_resources`` (``qp.estimate``): the
program is taken at ``level="top"`` and its operators are projected onto the gate set through
the rules' registered resources. ``qp.estimate`` still runs Catalyst's capture, which traces
every reachable decomposition rule, so its cost is close to the compile's.

Two sets of programs, each in its own process under :func:`~dfthc.testing.measure.run_measured`
(wall time and peak memory of the whole process, imports included):

* the walk and the controlled walk of the five report systems (``resource_report.REAL``);
* the walk at every point of the scaling sweep (``scaling_sweep.N_SWEEP`` and ``R_SWEEP``).

Each process reports the time of the import, of the classical tables and of the estimate (wall
and CPU), and asserts that the estimated Toffolis equal the closed form. The whole run takes a
few minutes. ``--system NAME PROGRAM`` or ``--point N R`` measures one program in this process.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

from scaling_sweep import FIXED_N, FIXED_R, N_SWEEP, R_SWEEP, _cpu_seconds  # noqa: E402

REAL = ("h2_sto3g_R2_B2_C1", "naphthalene", "fe2s2", "fe4s4", "femoco54")
"""The report systems of the notebook's Section 9, smallest first."""
PROGRAMS = ("DFTHCWalk", "ControlledDFTHCWalk")


def _estimate(qfunc, num_wires, closed_form: int, cpu_before: float) -> dict:
    from dfthc.compile import estimated_resources

    start = time.perf_counter()
    r = estimated_resources(qfunc, num_wires)
    seconds = time.perf_counter() - start
    assert r.toffoli == closed_form, (r.toffoli, closed_form)
    return dict(wires=r.num_wires, toffoli=r.toffoli, gates=sum(r.counts.values()),
                measurements=r.physical_measurements, counts=r.counts,
                estimate_s=round(seconds, 2),
                estimate_cpu_s=round(_cpu_seconds() - cpu_before, 2))


def _quiet_imports() -> float:
    start = time.perf_counter()
    import warnings

    import pennylane  # noqa: F401

    from dfthc.testing.resources import UNRESOLVED_BRANCH_MESSAGE

    warnings.filterwarnings("ignore", message=UNRESOLVED_BRANCH_MESSAGE, category=UserWarning)
    return time.perf_counter() - start


def measure_system(name: str, program: str) -> dict:
    """Estimate one report program in this process."""
    import_s = _quiet_imports()
    start = time.perf_counter()
    import resource_report as rr

    import dfthc

    import_s += time.perf_counter() - start
    start = time.perf_counter()
    s = rr.build_system(name)
    controlled = program == "ControlledDFTHCWalk"
    qfunc, num_wires = rr.walk_program(s, controlled)
    tables_s, cpu = time.perf_counter() - start, _cpu_seconds()
    closed = dfthc.costs.walk(s.params, controlled).toffoli
    return dict(system=name, program=program, import_s=round(import_s, 2),
                tables_s=round(tables_s, 2)) | _estimate(qfunc, num_wires, closed, cpu)


def measure_point(N: int, R: int) -> dict:
    """Estimate one walk of the scaling sweep in this process (its program as
    ``scaling_sweep.measure_point`` compiles it)."""
    import_s = _quiet_imports()
    start = time.perf_counter()
    import pennylane as qp

    import dfthc
    from dfthc.costs_reference import default_params
    from dfthc.data.factors import random_factors
    from dfthc.ops.walk import DFTHCWalk
    from dfthc.registers import WalkLayout

    import_s += time.perf_counter() - start
    start = time.perf_counter()
    B = C = n_plus = N // 2
    params = default_params(N, R, B, C, n_plus)
    tables = dfthc.WalkTables.from_factors(random_factors(N, R, B, C, n_plus=n_plus, seed=0),
                                           params)
    layout = WalkLayout.from_params(params)
    tables_s, cpu = time.perf_counter() - start, _cpu_seconds()

    def qfunc():
        qp.PhaseGradientStatePrep(layout.phase_grad)
        DFTHCWalk(params.as_compilable(), tables.as_compilable(), **layout.groups())

    closed = dfthc.costs.walk(params, False).toffoli
    return dict(N=N, R=R, B=B, C=C, import_s=round(import_s, 2),
                tables_s=round(tables_s, 2)) | _estimate(qfunc, layout.num_wires, closed, cpu)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--system", nargs=2, metavar=("NAME", "PROGRAM"))
    parser.add_argument("--point", nargs=2, type=int, metavar=("N", "R"))
    parser.add_argument("--out", type=Path, default=ROOT / "docs" / "estimate.json")
    args = parser.parse_args()
    if args.system:
        print("RESULT", json.dumps(measure_system(*args.system)), flush=True)
        return 0
    if args.point:
        print("RESULT", json.dumps(measure_point(*args.point)), flush=True)
        return 0

    sys.path.insert(0, str(ROOT / "src"))
    from dfthc.testing.measure import run_measured
    from dfthc.testing.provenance import environment

    env = {**os.environ, "PYTHONPATH": str(ROOT / "src"),
           "CATALYST_SILENCE_RULE_LOWERING_WARNINGS": "0"}

    def run(flag: str, *values) -> dict:
        command = [sys.executable, __file__, flag, *map(str, values)]
        result = run_measured(command, timeout_s=1800, env=env, cwd=ROOT)
        line = next((s for s in result.stdout.splitlines() if s.startswith("RESULT ")), None)
        if line is None:
            raise RuntimeError(f"{flag} {values} failed:\n" + result.stderr[-2000:])
        record = json.loads(line.removeprefix("RESULT "))
        record.update(wall_s=round(result.seconds, 1), peak_mb=round(result.peak_mb, 1))
        print(json.dumps({k: v for k, v in record.items() if k != "counts"}), flush=True)
        return record

    systems = [run("--system", name, program) for name in REAL for program in PROGRAMS]
    cases = ([("N", n, FIXED_R) for n in N_SWEEP]
             + [("R", FIXED_N, r) for r in R_SWEEP if r != FIXED_R])
    points = [run("--point", N, R) | {"sweep": sweep} for sweep, N, R in cases]
    out = {"environment": environment() | {"platform": platform.platform()},
           "systems": systems, "points": points}
    args.out.write_text(json.dumps(out, indent=1) + "\n")
    print("wrote", args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
