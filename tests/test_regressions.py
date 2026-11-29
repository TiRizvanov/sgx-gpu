"""Check repeated builds and batch-script failures without CUDA or Slurm."""

import os
from pathlib import Path
import shlex
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]


def run(command, cwd, **env):
    return subprocess.run(command, cwd=cwd, env={**os.environ, **env},
                          capture_output=True, text=True, timeout=60)


def write_executable(path, body):
    path.write_text("#!/bin/bash\n" + body)
    path.chmod(0o755)


class RepeatedBuilds(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        scratch = tempfile.TemporaryDirectory(prefix="sgx-repeats-")
        cls.addClassCleanup(scratch.cleanup)
        cls.driver = Path(scratch.name) / "repeat_failure"
        compiler = shlex.split(os.environ.get("CXX", "c++"))
        subprocess.run(compiler + [
            "-O2", "-std=c++17", "-Wall", "-Wextra", "-Wno-unknown-pragmas",
            "tests/repeat_failure.cpp", "src/harness.cpp", "src/system.cpp",
            "-o", str(cls.driver),
        ], cwd=ROOT, check=True, timeout=60)

    def test_every_successful_build_is_checked(self):
        result = run([str(self.driver), "data/water1_sto3g", "--repeat", "3"],
                     ROOT, TEST_FAIL_RUN="0")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stderr.splitlines(),
                         ["checked run 1", "checked run 2", "checked run 3"])
        self.assertEqual(result.stdout.count("check against k_ref.bin"), 1)
        self.assertIn("median total of 3 runs", result.stdout)
        self.assertTrue(result.stdout.rstrip().endswith("PASS"))

    def test_failure_on_any_build_stops_the_driver(self):
        for fail_run in (1, 2, 3):
            with self.subTest(fail_run=fail_run):
                result = run([str(self.driver), "data/water1_sto3g", "--repeat", "3"],
                             ROOT, TEST_FAIL_RUN=str(fail_run))
                self.assertEqual(result.returncode, 1, result.stderr)
                checked = [line for line in result.stderr.splitlines()
                           if line.startswith("checked run")]
                self.assertEqual(checked, [f"checked run {n}" for n in range(1, fail_run + 1)])
                self.assertIn(f"failed on run {fail_run} of 3", result.stderr)
                self.assertIn(f"median total of {fail_run} run", result.stdout)
                self.assertEqual(result.stdout.count("check against k_ref.bin"), 1)
                self.assertTrue(result.stdout.rstrip().endswith("FAIL"))


class BatchScripts(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory(prefix="sgx-batch-")
        self.addCleanup(scratch.cleanup)
        self.work = Path(scratch.name)
        for name in ("a", "b", "c"):
            (self.work / "data" / name).mkdir(parents=True)
        write_executable(self.work / "sgx_gpu", 'echo "$1"\n'
                         'if [[ "$1" == data/b/ ]]; then exit "${FAIL_STATUS:-0}"; fi\n')

    def test_run_script_success(self):
        result = run(["bash", str(ROOT / "scripts/run_gpu.sbatch")], self.work, FAIL_STATUS="0")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.split(), ["data/a/", "data/b/", "data/c/"])

    def test_run_script_preserves_failure_and_stops(self):
        result = run(["bash", str(ROOT / "scripts/run_gpu.sbatch")], self.work, FAIL_STATUS="7")
        self.assertEqual(result.returncode, 7, result.stderr)
        self.assertEqual(result.stdout.split(), ["data/a/", "data/b/"])

    def test_run_script_missing_binary(self):
        (self.work / "sgx_gpu").unlink()
        result = run(["bash", str(ROOT / "scripts/run_gpu.sbatch")], self.work)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("./sgx_gpu:", result.stderr)

    def test_python_script_runs_tests_then_each_benchmark(self):
        # A fake PYTHON that prints its script and system, and fails on FAIL_ON.
        write_executable(self.work / "python", 'echo "$1" "${2:-}"\n'
                         'if [[ "$1 ${2:-}" == "$FAIL_ON" ]]; then exit 5; fi\n')
        script = str(ROOT / "scripts/run_python.sbatch")
        python = str(self.work / "python")
        for fail_on, status, expected in (
                ("none", 0, ["tests/test_python.py", "tools/scf_benchmark.py a", "tools/scf_benchmark.py b"]),
                ("tests/test_python.py ", 5, ["tests/test_python.py"]),
                ("tools/scf_benchmark.py a", 5, ["tests/test_python.py", "tools/scf_benchmark.py a"])):
            with self.subTest(fail_on=fail_on):
                result = run(["bash", script, "a", "b"], self.work, PYTHON=python, FAIL_ON=fail_on)
                self.assertEqual(result.returncode, status, result.stderr)
                self.assertEqual([line.strip() for line in result.stdout.splitlines() if line.strip()], expected)

    def test_profile_script_success_and_failures(self):
        cuda = self.work / "cuda"
        (cuda / "bin").mkdir(parents=True)
        write_executable(cuda / "bin/ncu", 'echo ncu\nexit "$NCU_STATUS"\n')
        write_executable(cuda / "bin/nsys", 'echo nsys\nexit "$NSYS_STATUS"\n')
        for ncu_status, nsys_status, expected in ((0, 0, ["ncu", "nsys"]),
                                                 (7, 0, ["ncu"]),
                                                 (0, 9, ["ncu", "nsys"])):
            with self.subTest(ncu=ncu_status, nsys=nsys_status):
                result = run(["bash", str(ROOT / "scripts/profile_gpu.sbatch"), "data/a", "test"],
                             self.work, CUDA_HOME=str(cuda), NCU_STATUS=str(ncu_status),
                             NSYS_STATUS=str(nsys_status))
                self.assertEqual(result.returncode, ncu_status or nsys_status, result.stderr)
                self.assertEqual(result.stdout.split(), expected)


if __name__ == "__main__":
    unittest.main()
