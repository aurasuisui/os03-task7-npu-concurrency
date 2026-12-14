"""Run with python3 -B test_offline.py. No device is opened by the stub."""
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest

from run_concurrency_bench import collect, report, groups

HERE = Path(__file__).resolve().parent
SDK = (Path(os.environ["RKNN_INC"]) if "RKNN_INC" in os.environ else HERE.parents[2] / "repos/tgoskits/benchmarks/starry/orangepi-5-plus-uvc-rknn/"
       "rknn-yolov8-image/3rdparty/rknpu2/include")
STUB = r"""
#include <rknn_api.h>
#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <unistd.h>
static int calls;
static bool mode(const char* name) {
    const char* m = getenv("T07_STUB");
    return m && !strcmp(m,name);
}
int rknn_init(rknn_context* c, void*, uint32_t, uint32_t, rknn_init_extend*) {
    *c=1; return mode("init") ? -1 : 0;
}
int rknn_destroy(rknn_context) {return mode("destroy") ? -1 : 0;}
int rknn_set_core_mask(rknn_context, rknn_core_mask) {return 0;}
int rknn_query(rknn_context, rknn_query_cmd cmd, void* info, uint32_t) {
    if(cmd==RKNN_QUERY_IN_OUT_NUM) *(rknn_input_output_num*)info = {1,2};
    if(cmd==RKNN_QUERY_OUTPUT_ATTR || cmd==RKNN_QUERY_INPUT_ATTR) {
        auto a=(rknn_tensor_attr*)info; a->size=1; a->n_dims=1; a->dims[0]=1;
    }
    if(cmd==RKNN_QUERY_PERF_RUN) return -1;
    return 0;
}
int rknn_inputs_set(rknn_context, uint32_t, rknn_input[]) {return 0;}
int rknn_run(rknn_context, rknn_run_extend*) {
    ++calls;
    usleep(2000);
    if(mode("warmup") || (calls>1 && mode("busy"))) {errno=EBUSY;return -3;}
    return 0;
}
int rknn_outputs_get(rknn_context, uint32_t n, rknn_output out[],rknn_output_extend*) {
    static char data[2];
    data[1]=calls>1 && mode("change");
    for(unsigned j=0;j<n;++j){out[j].buf=&data[j]; out[j].size=1;}
    if(mode("empty") && calls>1) out[1].buf=nullptr;
    if(mode("size") && calls>1) out[1].size=2;
    return 0;
}
int rknn_outputs_release(rknn_context, uint32_t, rknn_output[]) {
    return (calls>1 && mode("release")) ? -9 : 0;
}
"""
FAKE = """
import os,sys,time
gate = int(os.environ["T07_READY_FD"])
os.write(gate,b'R')
os.close(gate)
start,stop = map(int,sys.stdin.readline().split())
if sys.argv[1]=="early": sys.exit(0)
if sys.argv[1]=="hang": time.sleep(100)
while time.monotonic_ns()<stop: time.sleep(0.001)
sys.exit(int(sys.argv[1]))
"""


class Offline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.temp.cleanup)
        cls.root = root = Path(cls.temp.name)
        (root / "stub.cpp").write_text(STUB)
        (root / "fake.py").write_text(FAKE)
        (root / "model").write_bytes(b"m")
        cls.env = dict(os.environ, RKNN_RUNTIME=str(root / "stub.so"))
        for args in (["-shared", "-fPIC", "stub.cpp", "-o", "stub.so"],
                     [HERE / "pair.cpp", "-o", "pair"],
                     [HERE / "rknn_multi_bench.cpp", "-ldl", "-o", "worker"]):
            subprocess.run(["g++", "-Wall", "-Wextra", "-Werror", "-isystem", SDK,
                            "-std=c++17", "-O2", *args], check=True, cwd=root)

    def launch(self, mode="pass", fake=None, extra=(), tags="AB"):
        path = Path(tempfile.mkdtemp(dir=self.root))
        cmd = [self.root / "pair", "60"]
        for idx, tag in enumerate(tags):
            if idx:
                cmd += ["--"]
            if idx and fake:
                cmd += [sys.executable, self.root / "fake.py", fake]
            else:
                cmd += [self.root / "worker", "--tag", tag, "--core-mask", str("AB".index(tag)),
                        "--model", self.root / "model", "--warmup", "1", *extra]
        with (path / "pair.log").open("w") as log:
            rc = subprocess.run(cmd, cwd=path, stdout=log, timeout=16,
                                env=dict(self.env, T07_STUB=mode)).returncode
        return path, rc, collect(path)

    def cli(self, *args):
        return subprocess.run([sys.executable, "-B", HERE / "run_concurrency_bench.py", *args],
                              cwd=self.root, env=self.env, capture_output=True, text=True,
                              timeout=20)

    def test_real_coordinator_and_local_matrix(self):
        path, rc, data = self.launch()
        self.assertEqual((rc, data["status"]), (0, "PASS"), data)
        self.assertGreater(data["fps"], 0)
        self.assertEqual(data["workers"][0]["reference"], data["workers"][1]["reference"])
        self.assertEqual(self.cli("--collect", path).returncode, 0)
        res = self.cli("--model-a", "model", "--model-b", "model", "--bin", "./worker",
                       "--duration-sec", ".06", "--log-dir", self.root)
        self.assertEqual(res.returncode, 0, res.stdout+res.stderr)
        results = json.loads((self.root/"bench_summary.json").read_text())
        self.assertEqual(len(results), 5)
        self.assertEqual(dict(groups(3, 7))["solo_B_pinned"], [("B", "1", 7)])
        self.assertEqual(dict(groups(3, 7))["concurrent_same"][1][1], "0")

    def test_b_rc3_missing_result_early_and_watchdog(self):
        for fake in ("3", "0", "early", "hang"):
            with self.subTest(fake=fake):
                path, rc, result = self.launch(fake=fake)
                self.assertEqual(result["status"], "INVALID")
                self.assertNotIn("fps", result)
                self.assertIn("N/A", report([result]))
                self.assertEqual(rc, 0 if fake == "0" else 2)
                self.assertNotEqual(self.cli("--collect", path).returncode, 0)
                if fake == "hang":
                    self.assertIn("watchdog", (path/"pair.log").read_text())

    def test_bad_warmup_init_and_destroy(self):
        for mode in ("warmup", "init", "destroy"):
            _, rc, r = self.launch(mode)
            self.assertEqual((rc, r["status"]), (2, "INVALID"))

    def test_measured_errors(self):
        for mode in ("busy", "release"):
            path, rc, result = self.launch(mode)
            self.assertEqual((rc, result["status"]), (1, "MEASURED_WITH_ERRORS"), result)
            self.assertEqual(result["fps"], 0)
            self.assertIsNone(result["workers"][0]["lat_p95_ms"])
            self.assertEqual(self.cli("--collect", path).returncode, 1)
            if mode == "busy":
                self.assertGreater(result["workers"][1]["ebusy"], 0)

    def test_missing_changed_and_bad_size(self):
        for mode in ("empty", "change", "size"):
            path, rc, result = self.launch(mode)
            self.assertEqual((rc, result["status"]), (1, "MISMATCH"), result)
            self.assertEqual(result["fps"], 0)
            self.assertEqual(result["workers"][1]["bad_output"], 1)
            self.assertEqual(self.cli("--collect", path).returncode, 1)

    def test_affinity_and_bad_option(self):
        cpu = min(os.sched_getaffinity(0))
        _, rc, data = self.launch(tags="A", extra=("--cpu-core", str(cpu)))
        self.assertEqual(rc, 0)
        self.assertEqual(data["workers"][0]["cpu"], cpu)
        _, rc, data = self.launch(tags="A", extra=("--cpu-core", "invalid"))
        self.assertEqual((rc, data["status"]), (2, "INVALID"))

    def test_corrupt_logs(self):
        path, _, data = self.launch()
        file = path / "B.log"
        src = file.read_text()
        for key, val in (("actual_ns", str(data["window"]["start_ns"]+5000001)),
                         ("end_ns", "1"), ("lat_p95_ms", "nan"), ("iters", "-1"),
                         ("errors", "2"), ("fps", "inf"), ("stop_ns", "1"),
                         ("reference", "-"), ("valid", "123456")):
            with self.subTest(key=key):
                file.write_text(re.sub(r"\b"+key+r"=\S+", key+"="+val, src))
                self.assertEqual(collect(path)["status"], "INVALID")
        file.write_text(src+src)
        self.assertEqual(collect(path)["status"], "INVALID")
        file.unlink()
        self.assertEqual(collect(path)["status"], "INVALID")

    def test_reference_and_counter_protocol(self):
        def add_stats(path, tag):
            s = [0]*29
            for idx in (0, 2, 4, 10, 16, 17, 28):
                s[idx] = 5
            s[11] = 1 << "AB".index(tag)
            with (path/"A.log").open("a") as f:
                print("MULTI_BENCH_STATS", *(f"s{i}={v}" for i, v in enumerate(s)), file=f)
        dirs = []
        for tag in "AB":
            path, _, data = self.launch(tags=tag)
            self.assertEqual(collect(path, "v0")["status"], "INVALID")
            add_stats(path, tag)
            dirs.append(path)
        res = self.cli("--collect", *dirs, "--version", "v0", "--write-refs", "refs.json")
        self.assertEqual(res.returncode, 0, res.stdout+res.stderr)
        self.assertIsNone(collect(dirs[0], "v0")["workers"][0]["stats"]["queued"])
        refs = json.loads((self.root/"refs.json").read_text())
        path, _, _ = self.launch(tags="A", extra=("--reference", refs["A"]["reference"]))
        add_stats(path, "A")
        self.assertEqual(collect(path, "v2", refs)["status"], "PASS")
        file = path/"A.log"
        raw = file.read_text()
        for wrong in ("s23=1", "s22=1", "s13=1"):
            file.write_text(raw.replace(wrong[:-1]+"0 ", wrong+" "))
            self.assertEqual(collect(path, "v2", refs)["status"], "INVALID")
        file.write_text(raw)
        refs["A"]["model_id"] = "wrong"
        self.assertEqual(collect(path, "v2", refs)["status"], "INVALID")

    def test_error_details_are_required(self):
        path, _, data = self.launch("busy", tags="A")
        file = path/"A.log"
        src = file.read_text()
        line = next(x for x in src.splitlines() if x.startswith("MULTI_BENCH_ERROR "))
        for changed in ("", line+"\n"+line, line.replace("run", "bad"),
                        line.replace("-3", "0"), line.replace("errno=16", "errno=17"),
                        re.sub(r"count=\d+", "count=0", line), line+" count=1"):
            with self.subTest(changed=changed):
                file.write_text(src.replace(line, changed))
                self.assertEqual(collect(path)["status"], "INVALID")
        row = data["workers"][0]
        self.assertEqual(row["stage_errors"]["run"],
                         dict(count=row["errors"], first_rc=-3, first_errno=16))

    def test_rejected_reference_windows(self):
        dirs = []
        for tag in "AB":
            path, _, _ = self.launch(tags=tag)
            dirs.append(path)
            stats = [0]*29
            for idx in (0, 2, 4, 10, 16, 17, 28):
                stats[idx] = 5
            stats[11] = 1 << "AB".index(tag)
            def record(changes):
                return "MULTI_BENCH_STATS " + " ".join(
                    f"s{i}={changes.get(i, v)}" for i, v in enumerate(stats)) + "\n"
            file = path/"A.log"
            src = file.read_text()
            file.write_text(src + record({}))
        for changes, expected in [
            ({17: 0, 19: 5}, "INVALID"), ({22: 1, 23: 2}, "INVALID"),
            ({12: 1}, "INVALID"), ({13: 7}, "INVALID"), ({21: 1}, "INVALID"),
            ({0: 4}, "INVALID"), ({16: 6, 17: 6}, "INVALID"),
            ({0: 6, 1: 1, 16: 6, 19: 1, 28: 6}, "MEASURED_WITH_ERRORS"),
            ({3: 1}, "MEASURED_WITH_ERRORS"), ({17: 4}, "MEASURED_WITH_ERRORS"),
            ({4: 5, 5: 1, 10: 4, 17: 4, 19: 1}, "MEASURED_WITH_ERRORS"),
            ({16: 6, 19: 1}, "MEASURED_WITH_ERRORS"), (None, "INVALID"),
        ]:
            with self.subTest(changes=changes):
                extra = "" if changes is not None else (
                    "MULTI_BENCH_ERROR stage=run count=1 first_rc=-3 first_errno=16\n")
                file.write_text(src + record(changes or {}) + extra)
                ref = path/"reject.json"
                proc = self.cli("--collect", *dirs, "--version", "v0", "--write-refs", ref)
                self.assertFalse(ref.exists())
                self.assertNotEqual(proc.returncode, 0)
                result = collect(path, "v0")
                self.assertEqual(result["status"], expected, result)
                if expected == "MEASURED_WITH_ERRORS":
                    self.assertGreater(result["fps"], 0)
                    self.assertEqual(result["workers"][0]["errors"], 0)
                    self.assertIn("Layout", report([result]))
                    if changes.get(1):
                        self.assertEqual(result["totals"]["chain_busy"], 1)
        file.write_text(src + record({8: 2, 9: 1}))
        result = collect(path, "v0")
        self.assertEqual(result["totals"]["chain_busy"], 0)
        self.assertIn("1/2", report([result]))

    def test_profile_and_performance(self):
        path, rc, r = self.launch(extra=("--profile",))
        file = path/"A.log"
        file.write_text(re.sub(r"(?m)^MULTI_BENCH_ERROR stage=perf.*$", "", file.read_text()))
        self.assertEqual(collect(path)["status"], "INVALID")
        self.assertEqual(r["status"], "PASS")
        self.assertEqual(rc, 0)
        self.assertIsNone(r["workers"][0]["profile"]["perf_run_ms"])
        _, rc, r = self.launch("change", extra=("--no-verify",))
        self.assertEqual(rc, 0)
        self.assertEqual(r["workers"][0]["reference"], "-")
        _, rc, r = self.launch("empty", extra=("--no-verify",))
        self.assertEqual((rc, r["status"]), (1, "MISMATCH"))


if __name__ == "__main__":
    unittest.main(verbosity=2)
