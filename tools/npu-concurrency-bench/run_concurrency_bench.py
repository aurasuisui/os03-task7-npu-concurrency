#!/usr/bin/env python3
"""D006 host-side collection. The board only needs pair and the RKNN worker."""
import argparse
import json
import math
import re
import subprocess
import tempfile
from pathlib import Path

COUNTERS = """layout_calls layout_busy lookup_calls lookup_busy submit_calls submit_busy
gem_calls gem_busy cleanup_calls cleanup_busy submit_ok mask queued wait_ns timeouts
quarantine ioctl_calls ioctl_ok ioctl_ebusy ioctl_eexist ioctl_timeout queue_timeout
faults fault_mask flags_or requested_or timeout_min_ms timeout_max_ms decoded""".split()
IDENTITY = ("model_id", "input_id", "api_id", "outputs", "reference")
ROLES = ("A", "B")


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def fields(log, key, optional=False):
    lines = [line.split()[1:] for line in log.splitlines() if line.startswith(key + " ")]
    if optional and not lines:
        return None
    require(len(lines) == 1, f"{key}: expected one record, got {len(lines)}")
    result = {}
    for item in lines[0]:
        name, value = item.split("=", 1)
        require(name and value and name not in result, f"bad {key} field {item}")
        result[name] = value
    return result


def integers(data, keys, signed=()):
    for key in keys:
        require(re.fullmatch("-?[0-9]+", data[key]), f"{key}: invalid integer")
        data[key] = int(data[key])
        require(data[key] >= 0 or key in signed, f"{key}: negative")


def numbers(data, keys):
    for key in keys:
        data[key] = float(data[key])
        require(math.isfinite(data[key]) and data[key] >= 0, f"{key}: invalid value")


def stage_errors(log, result):
    details = {}
    first = {k: 0 for k in ("ebusy", "eexist", "etimedout", "other_err")}
    for line in log.splitlines():
        if not line.lstrip().startswith("MULTI_BENCH_ERROR"):
            continue
        entry = fields(line.strip(), "MULTI_BENCH_ERROR")
        stage = entry.pop("stage")
        require(stage in ("set", "run", "get", "release", "perf") and stage not in details,
                "unknown or duplicate error stage")
        require(set(entry) == {"count", "first_rc", "first_errno"}, "bad error detail")
        integers(entry, entry.keys(), ("first_rc",))
        require(entry["count"] > 0 and entry["first_rc"] != 0, "empty error detail")
        details[stage] = entry
        if stage != "perf":
            bucket = {16: "ebusy", 17: "eexist", 110: "etimedout"}.get(
                entry["first_errno"], "other_err")
            first[bucket] += 1
    require(all(first[k] <= result[k] for k in first), "first errno contradicts totals")
    require(sum(v["count"] for k, v in details.items() if k != "perf") == result["errors"],
            "stage count")
    require(details.get("perf", {}).get("count", 0) ==
            result.get("profile", {}).get("perf_query_err", 0), "perf error count")
    return details


def worker(log, pair, rc, version, refs):
    require(rc in (0, 1), f"worker rc={rc}")
    cfg = fields(log, "MULTI_BENCH_CONFIG")
    r = fields(log, "MULTI_BENCH_RESULT")
    require(cfg["tag"] == r["tag"], "tag differs")
    integers(cfg, ["outputs", "cpu", "warmup"], ["cpu"])
    require(cfg["outputs"] and cfg["cpu"] >= -1, "bad configuration")
    require(cfg["mode"] in ("verify", "perf", "profile"), "unknown mode")
    for k in IDENTITY[:3]:
        require(re.fullmatch("[0-9a-f]{16}", cfg[k]), "bad identity")
    integers(r, """start_ns stop_ns actual_ns end_ns attempted iters valid late late_ns
             error_ns errors ebusy eexist etimedout other_err mismatch fixed bad_frame
             bad_output""".split(), ("bad_frame", "bad_output"))
    numbers(r, "wall_sec fps lat_avg_ms lat_p50_ms lat_p95_ms lat_p99_ms".split())
    start, stop = pair["start_ns"], pair["stop_ns"]
    require((r["start_ns"], r["stop_ns"]) == (start, stop), "different window")
    require(start <= r["actual_ns"] <= start + 5_000_000 and
            r["actual_ns"] < stop <= r["end_ns"] <= stop + 10_000_000_000, "late/early")
    sec = (stop - start) / 1e9
    n, errors, bad = r["iters"], r["errors"], r["mismatch"]
    require(r["attempted"] == n + errors > 0, "attempt count")
    require(errors == sum(r[k] for k in ("ebusy", "eexist", "etimedout", "other_err")),
            "errno count")
    require(r["late"] <= min(n, 1) and bad <= r["attempted"] and
            max(0, n-r["late"]-bad) <= r["valid"] <= n-max(r["late"], bad-errors),
            "success count")
    require(abs(r["wall_sec"]-sec) < 1e-9 and abs(r["valid"]/sec-r["fps"]) < 1e-6,
            "window throughput")
    require(r["lat_p50_ms"] <= r["lat_p95_ms"] <= r["lat_p99_ms"], "percentiles")
    require(not bad or (1 <= r["bad_frame"] <= r["attempted"] and
                        -1 <= r["bad_output"] < cfg["outputs"]), "mismatch location")
    require(rc == int(bool(errors or bad or not r["valid"])), "rc/count disagreement")
    if not n:
        for key in ("lat_avg_ms", "lat_p50_ms", "lat_p95_ms", "lat_p99_ms"):
            r[key] = None
    r.update(cfg, rc=rc)
    require(r["fixed"] in (0, 1), "fixed reference flag")
    if cfg["mode"] == "perf":
        require(not r["fixed"] and r["reference"] == "-", "unexpected verification")
    elif r["reference"] != "-":
        items = r["reference"].split(",")
        require(len(items) == cfg["outputs"], "output count")
        for index, item in enumerate(items):
            require(re.fullmatch(fr"{index}:[1-9]\d*:\d+:\d+(x\d+)*:[0-9a-f]{{16}}", item),
                    f"bad output {index}")
    else:
        require(not r["valid"] and not r["fixed"], "missing reference")
    if refs:
        ref = refs[r["tag"]]
        verify = cfg["mode"] != "perf"
        require(not verify or r["fixed"], "missing fixed reference")
        require(all(r[k] == ref[k] for k in (IDENTITY if verify else IDENTITY[:-1])),
                "V0 reference differs")
    if cfg["mode"] == "profile":
        p = fields(log, "MULTI_BENCH_PROFILE")
        integers(p, ["samples", "perf_samples", "perf_query_err"])
        require(p["samples"] == n == p["perf_samples"] + p["perf_query_err"], "perf count")
        numbers(p, ["inputs_set_ms", "run_ms", "outputs_get_ms", "verify_ms"])
        if p["perf_samples"]:
            numbers(p, ["perf_run_ms"])
        else:
            require(p["perf_run_ms"] == "NA", "missing optional perf sample")
            p["perf_run_ms"] = None
        r["profile"] = p
    else:
        require(fields(log, "MULTI_BENCH_PROFILE", optional=True) is None, "unexpected profile")
    r["stage_errors"] = stage_errors(log, r)
    stats = fields(log, "MULTI_BENCH_STATS", optional=version == "linux")
    if stats is not None:
        keys = [f"s{i}" for i in range(len(COUNTERS))]
        require(set(stats) == set(keys), "unknown or missing stats")
        integers(stats, keys)
        s = dict(zip(COUNTERS, (stats[k] for k in keys)))
        require(all(s[name+"_busy"] <= s[name+"_calls"]
                    for name in ("layout", "lookup", "submit", "gem", "cleanup")), "Busy count")
        require(s["submit_ok"] + s["submit_busy"] + s["timeouts"] + s["quarantine"]
                <= s["submit_calls"] <= s["ioctl_calls"], "driver count")
        require(sum(s[k] for k in ("ioctl_ok", "ioctl_ebusy", "ioctl_eexist", "ioctl_timeout"))
                <= s["ioctl_calls"], "ioctl count")
        require(s["queue_timeout"] <= s["queued"] <= s["submit_calls"] - s["submit_busy"], "queue count")
        # Writeback to userspace may fail after driver success. Busy, EEXIST
        # and timeout, however, cannot be returned by that copy.
        rejected = sum(s[k] for k in ("ioctl_ebusy", "ioctl_eexist", "ioctl_timeout"))
        require(s["ioctl_ok"] <= s["submit_ok"] <= s["ioctl_calls"] - rejected,
                "driver/ioctl outcomes disagree")
        require(s["submit_calls"] <= s["layout_calls"] - s["layout_busy"] and
                s["layout_calls"] <= s["decoded"] <= s["ioctl_calls"] and
                s["timeout_min_ms"] <= s["timeout_max_ms"], "request count or timeout")
        require(bool(s["submit_ok"]) == bool(s["mask"]), "success mask")
        if not s["decoded"]:
            for k in ("flags_or", "requested_or", "timeout_min_ms", "timeout_max_ms"):
                require(s[k] == 0, f"unexpected {k} without decoded request")
                s[k] = None
        require(not n or s["submit_ok"] > 0, "no driver observation")
        if s["submit_ok"] and cfg["core"] in ("0", "1", "2"):
            require(s["mask"] == 1 << int(cfg["core"]), "wrong core")
        if version == "v0":
            for k in ("queued", "wait_ns", "queue_timeout", "faults", "fault_mask"):
                require(s[k] == 0, f"unexpected V0 {k}")
                s[k] = None
        for suffix in ("busy", "calls"):
            s["chain_"+suffix] = sum(s[k+"_"+suffix] for k in ("layout", "lookup", "submit"))
        if version == "v2":
            require(s["queue_timeout"] <= s["timeouts"] and (s["queued"] or not s["wait_ns"]),
                    "queue outcome")
            require(s["faults"] <= s["quarantine"] and bool(s["faults"]) == bool(s["fault_mask"]),
                    "fault outcome")
        r["stats"] = s
    return r


def collect(folder, version="linux", refs=None, expected=None):
    folder = Path(folder)
    result = dict(path=str(folder), version=version, status="INVALID", workers=[])
    try:
        log = (folder / "pair.log").read_text()
        require("PAIR_INVALID" not in log, log[-300:])
        p = fields(log, "PAIR_RESULT")
        integers(p, ["count", "start_ns", "stop_ns", "rc_a", "rc_b"], ["rc_b"])
        result["window"] = p
        require(p["count"] in (1, 2) and (p["count"] == 1) == (p["rc_b"] == -1),
                "worker count")
        require(p["start_ns"] > 0 and 10_000_000 <= p["stop_ns"]-p["start_ns"]
                <= 3_600_000_000_000, "duration")
        require((folder / "B.log").exists() == (p["count"] == 2), "missing/extra worker log")
        rows = [worker((folder / (role+".log")).read_text(), p, p["rc_"+role.lower()],
                       version, refs) for role in ROLES[:p["count"]]]
        require(len({r["tag"] for r in rows}) == len(rows), "duplicate worker")
        require(len({(r["mode"], r["warmup"]) for r in rows}) == 1, "mixed modes")
        if expected:
            require([(r["tag"], r["core"], r["cpu"]) for r in rows] == expected, "wrong group")
        if version != "linux" and not refs:
            require(version == "v0" and len(rows) == 1 and rows[0]["mode"] == "verify"
                    and not rows[0]["fixed"], "V0 references required")
        reasons = []
        for r in rows:
            if r["mismatch"]:
                reasons.append(f"{r['tag']} mismatch")
            if r["errors"] or not r["valid"]:
                reasons.append(f"{r['tag']} errors or no in-window success")
            s = r.get("stats", {})
            if s and (s["chain_busy"] or s["submit_calls"] > s["submit_ok"] or
                      s["ioctl_calls"] > s["ioctl_ok"]):
                reasons.append(f"{r['tag']} request rejected or writeback failed")
            if s.get("quarantine") or s.get("faults") or s.get("timeouts"):
                reasons.append(f"{r['tag']} fault/timeout/isolation")
        result.update(workers=rows, reasons=reasons,
                      status="MISMATCH" if any(r["mismatch"] for r in rows) else
                      "MEASURED_WITH_ERRORS" if reasons else "PASS",
                      fps=sum(r["valid"] for r in rows)*1e9/(p["stop_ns"]-p["start_ns"]))
        if all("stats" in r for r in rows):
            result["totals"] = {k: sum(r["stats"][k] for r in rows)
                                for k in COUNTERS + ["chain_busy", "chain_calls"] if k not in ("mask", "fault_mask", "flags_or", "requested_or",
                                              "timeout_min_ms", "timeout_max_ms")
                                and rows[0]["stats"][k] is not None}
    except (KeyError, ValueError, OSError, OverflowError, TypeError) as exc:
        result["reasons"] = [str(exc)]
    return result

def groups(a, b, auto=False):
    solo_a, solo_b = ("A", "0", -1), ("B", "1", -1)
    solo_b0 = ("B", "0", -1)
    yield "solo_A", [solo_a]
    yield "solo_B", [solo_b]
    yield "solo_B0", [solo_b0]
    yield "concurrent_unpinned", [solo_a, solo_b]
    yield "concurrent_same", [solo_a, solo_b0]
    if a is not None and b is not None:
        pinned = [("A", "0", a), ("B", "1", b)]
        yield "solo_A_pinned", pinned[:1]
        yield "solo_B_pinned", pinned[1:]
        yield "concurrent_pinned", pinned
    if auto:
        yield "concurrent_auto", [("A", "auto", -1), ("B", "auto", -1)]


def run_local(args, matrix, refs):
    # Linux rehearsal only. Stop after an invalid run and keep every raw log.
    root = Path(tempfile.mkdtemp(prefix="t07-", dir=args.log_dir))
    print("logs", root)
    pair = str(Path(args.pair).resolve())
    worker_path = str(Path(args.bin).resolve())
    for group, expected in matrix.items():
        path = root / group
        path.mkdir()
        cmd = [pair, str(round(args.duration_sec * 1000))]
        for idx, (tag, core, cpu) in enumerate(expected):
            model, inp = ((args.model_a, args.input_a) if tag == "A"
                          else (args.model_b, args.input_b))
            if idx:
                cmd.append("--")
            cmd += [worker_path, "--tag", tag, "--model", str(Path(model).resolve()),
                    "--core-mask", core, "--warmup", str(args.warmup)]
            if inp:
                cmd += ["--input", str(Path(inp).resolve())]
            if cpu != -1:
                cmd += ["--cpu-core", str(cpu)]
            if tag in refs:
                cmd += ["--reference", refs[tag]["reference"]]
        try:
            with (path / "pair.log").open("w") as log:
                rc = subprocess.run(cmd, cwd=path, stdout=log, stderr=subprocess.STDOUT,
                                    timeout=145 + args.duration_sec).returncode
            result = collect(path, "linux", refs if len(refs) == 2 else None, expected)
            if rc not in (0, 1) or (result["workers"] and
                    rc != max(w["rc"] for w in result["workers"])):
                result = dict(path=str(path), status="INVALID", reasons=[f"pair rc={rc}"],
                              workers=[])
        except (OSError, subprocess.TimeoutExpired) as exc:
            result = dict(path=str(path), status="INVALID", reasons=[str(exc)], workers=[])
        result.update(group=group, command=cmd, names=[args.name_a, args.name_b])
        yield result
        if result["status"] != "PASS":
            return
        if group in ("solo_A", "solo_B"):
            r = result["workers"][0]
            refs[r["tag"]] = {k: r[k] for k in IDENTITY}


def report(results):
    def columns(s):
        def group(*keys):
            return "/".join(str(s[k]) for k in keys) if all(s.get(k) is not None for k in keys) else "N/A"
        cells = [group(k+"_busy", k+"_calls")
                 for k in ("layout", "lookup", "submit", "chain", "gem", "cleanup")]
        cells.extend([group("ioctl_ok", "ioctl_calls"), group("queued", "wait_ns")])
        return " | ".join(cells)

    lines = ["# T07", "", "| Group | Status | Worker | Mode | Core/CPU | Good/attempts | "
             "FPS | P95 ms (n) | Runtime errors/mismatch | Layout Busy/calls | Lookup Busy/calls | "
             "Submit Busy/calls | Chain Busy/calls | GEM Busy/calls | Cleanup Busy/calls | "
             "ioctl OK/calls | Queued/wait ns |", "|" + "---|"*17]
    for result in results:
        name = result.get("group", result["path"])
        status = result["status"]
        for r in result["workers"]:
            p95 = r["lat_p95_ms"] if r["iters"] else "N/A"
            lines.append(f"| {name} | {status} | {r['tag']} | {r['mode']} | "
                         f"{r['core']}/{r['cpu']} | {r['valid']}/{r['attempted']} | "
                         f"{r['fps']} | {p95} ({r['iters']}) | {r['errors']}/{r['mismatch']} | "
                         f"{columns(r.get('stats', {}))} |")
        if not result["workers"]:
            lines.append(f"| {name} | INVALID |" + " N/A |"*15)
        elif len(result["workers"]) > 1:
            lines.append(f"| {name} | {status} | Total | | | | {result['fps']:.4f} | | | "
                         f"{columns(result.get('totals', {}))} |")
    lines += ["", "Chain counts layout, lookup and submit calls. Runtime and ioctl "
              "outcomes are reported separately. See JSON for stage details.", ""]
    for result in results:
        if result["reasons"]:
            lines.append(f"- {result['path']} — " + ", ".join(result["reasons"]))
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--collect", nargs="+", type=Path)
    ap.add_argument("--group")
    ap.add_argument("--version", choices=["linux", "v0", "v2"], default="linux")
    ap.add_argument("--refs", type=Path)
    ap.add_argument("--write-refs", type=Path)
    ap.add_argument("--bin", default="./rknn_multi_bench")
    ap.add_argument("--pair", default="./pair")
    ap.add_argument("--log-dir", default=None)
    for suffix in ("a", "b"):
        ap.add_argument("--model-" + suffix)
        ap.add_argument("--input-" + suffix)
        ap.add_argument("--name-" + suffix, default="Model"+suffix.upper())
        ap.add_argument("--big-core-" + suffix, type=int)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--duration-sec", type=float, default=10)
    ap.add_argument("--include-auto", action="store_true")
    ap.add_argument("--out-json", type=Path, default=Path("bench_summary.json"))
    ap.add_argument("--out-md", type=Path, default=Path("bench_summary.md"))
    a = ap.parse_args()
    ca, cb = a.big_core_a, a.big_core_b
    if (ca is None) != (cb is None) or (ca is not None and (ca == cb or min(ca, cb) < 0)):
        ap.error("supply two distinct verified CPU IDs or omit both")
    matrix = dict(groups(ca, cb, a.include_auto))
    if a.group and a.group not in matrix:
        ap.error(f"select a group in {list(matrix)}")
    refs = {}
    if a.refs:
        refs = json.loads(a.refs.read_text())
        if set(refs) != set(ROLES):
            ap.error("expected both V0 references")
    if a.write_refs:
        if (a.version != "v0" or a.refs or a.group or not a.collect or len(a.collect) != 2):
            ap.error("reference capture needs V0 solo_A and solo_B directories in order")
        results = [collect(path, "v0", expected=matrix["solo_"+tag])
                   for path, tag in zip(a.collect, ROLES)]
        if all(r["status"] == "PASS" and r["workers"][0]["valid"] >= 2 for r in results):
            with a.write_refs.open("x") as out:
                json.dump({row["tag"]: {k: row[k] for k in IDENTITY}
                           for result in results for row in result["workers"]}, out, indent=2)
        else:
            for result in results:
                if result["status"] == "PASS" and result["workers"][0]["valid"] < 2:
                    result.update(status="INVALID", reasons=["insufficient reference samples"])
    elif a.collect:
        if a.version != "linux" and (not a.group or not refs):
            ap.error("StarryOS collection requires --group and --refs")
        results = [collect(path, a.version, refs, matrix.get(a.group)) for path in a.collect]
        for result in results:
            if a.group:
                result["group"] = a.group
    else:
        if a.version != "linux" or not a.model_a or not a.model_b or a.group:
            ap.error("local Linux runs need two models, use --collect for board logs")
        results = list(run_local(a, matrix, refs))
    a.out_json.write_text(json.dumps(results, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    md = report(results)
    a.out_md.write_text(md, encoding="utf-8")
    print(md)
    return int(not results or any(r["status"] != "PASS" for r in results))


if __name__ == "__main__":
    raise SystemExit(main())
