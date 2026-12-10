###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Audits which tests use how many GPUs and how much GPU memory, with gpu_audit_plugin.py.

    gpu_audit.py sample <dir>
        In the GPU workload: every 2 s reads each process's GPU memory per device from the amdgpu DRM
        fdinfo of its render nodes, and appends to <dir>/procs.jsonl who used it: the test that
        <dir>/current/<pid> of the nearest pytest ancestor names, or else its PRIMUS_AUDIT_TEST. Each
        test's subprocess use goes to <dir>/log.txt once the test is done.
    gpu_audit.py analyze <dir | job log> [--out <dir>] [--min-mib <MiB>]
        Classifies every test module as cpu_only or by the GPUs it uses (1, 2, 4, 8), from the plugin's
        tests-*.jsonl and procs.jsonl, or from the "🔎" lines of a job log if those are lost. Writes
        modules.csv and tests.csv and prints a Markdown report.
"""

import argparse
import collections
import csv
import glob
import json
import os
import re
import subprocess
import time

INTERVAL = 2


def _bdf_to_gpu():
    try:
        out = subprocess.run(["amd-smi", "list", "--json"], capture_output=True, text=True, timeout=60).stdout
        return {g["bdf"].lower(): int(g["gpu"]) for g in json.loads(out)}
    except (OSError, subprocess.SubprocessError, ValueError, KeyError, TypeError):
        return {}


def _kib(text, *keys):
    for key in keys:
        m = re.search(rf"^{key}:\s*(\d+)\s*(\w*)", text, re.M)
        if m:
            return int(m.group(1)) * {"": 1 / 1024, "KiB": 1, "MiB": 1024, "GiB": 2**20}.get(m.group(2), 1)
    return 0


def scan(bdfs):
    """{(pid, gpu): VRAM MiB}; a DRM client that several processes share (fork) counts once."""
    usage, clients = collections.Counter(), set()
    for pid in filter(str.isdigit, os.listdir("/proc")):
        try:
            fds = os.listdir(f"/proc/{pid}/fd")
        except OSError:
            continue
        for fd in fds:
            try:
                if not os.readlink(f"/proc/{pid}/fd/{fd}").startswith("/dev/dri/renderD"):
                    continue
                with open(f"/proc/{pid}/fdinfo/{fd}") as f:
                    info = f.read()
            except OSError:
                continue
            client = re.search(r"^drm-client-id:\s*(\d+)", info, re.M)
            pdev = re.search(r"^drm-pdev:\s*(\S+)", info, re.M)
            if not pdev or (client and client.group(1) in clients):
                continue
            if client:
                clients.add(client.group(1))
            bdf = pdev.group(1).lower()
            if bdf not in bdfs:
                bdfs[bdf] = len(bdfs)
            usage[(int(pid), bdfs[bdf])] += _kib(info, "drm-memory-vram", "drm-resident-vram") / 1024
    return usage


def _ppid(pid):
    with open(f"/proc/{pid}/stat") as f:
        return int(f.read().rsplit(")", 1)[1].split()[1])


def running(directory):
    """{pytest pid: test} of the tests running now."""
    tests = {}
    for name in os.listdir(os.path.join(directory, "current")):
        try:
            with open(os.path.join(directory, "current", name)) as f:
                test = f.read().strip()
        except OSError:
            continue
        if test and name.isdigit():
            tests[int(name)] = test
    return tests


def _environ_test(pid):
    with open(f"/proc/{pid}/environ", "rb") as f:
        for kv in f.read().split(b"\0"):
            if kv.startswith(b"PRIMUS_AUDIT_TEST="):
                return kv.split(b"=", 1)[1].decode(errors="replace")
    return None


def owner(directory, pid, now_running):
    """(pytest pid, test, how) for a process: the test of its nearest ancestor with a current-test file;
    else its PRIMUS_AUDIT_TEST; else the one test running now, if only one is. (None, None, None) if none."""
    p = pid
    try:
        for _ in range(64):
            if os.path.exists(os.path.join(directory, "current", str(p))):
                return p, now_running.get(p), "ancestor"
            p = _ppid(p)
            if p <= 1:
                break
        test = _environ_test(pid)
        if test:
            return None, test, "environ"
    except (OSError, ValueError, IndexError):
        pass
    if len(now_running) == 1:
        ((p, test),) = now_running.items()
        return p, test, "only running test"
    return None, None, None


def _cmdline(pid):
    try:
        with open(f"/proc/{pid}/cmdline", "rb") as f:
            return f.read().replace(b"\0", b" ").decode(errors="replace").strip()[:200]
    except OSError:
        return "?"


def _log(directory, line):
    with open(os.path.join(directory, "log.txt"), "a") as log:
        log.write(line + "\n")


def sample(directory):
    """Each test's subprocesses go to log.txt once the test is done, and so does every process with GPU
    memory that no test owns (an "orphan"), with its command line and the tests running when it was seen."""
    os.makedirs(os.path.join(directory, "current"), exist_ok=True)
    bdfs = _bdf_to_gpu()
    children, orphans = {}, {}
    with open(os.path.join(directory, "procs.jsonl"), "a", buffering=1) as out:
        while True:
            now = time.time()
            now_running, rows = running(directory), []
            for (pid, gpu), mib in sorted(scan(bdfs).items()):
                if mib < 1:
                    continue
                parent, test, how = owner(directory, pid, now_running)
                rows.append([pid, parent, gpu, round(mib), test, how])
                if pid == parent:
                    continue
                if test:
                    use = children.setdefault(test, {"gpus": {}, "first": now, "how": set()})
                    use["how"].add(how)
                else:
                    use = orphans.setdefault(pid, {"gpus": {}, "first": now, "cmd": _cmdline(pid)})
                    use["running"] = sorted(set(now_running.values()))
                use["gpus"][gpu] = max(use["gpus"].get(gpu, 0), round(mib))
                use["last"], use["emitted"] = now, False
            out.write(json.dumps({"t": round(now, 1), "p": rows}) + "\n")
            for key, use in list(children.items()) + list(orphans.items()):
                if now - use["last"] <= 10 or use.get("emitted"):
                    continue
                use["emitted"] = True
                gpus = sorted(use["gpus"])
                usage = (
                    f"gpus={','.join(map(str, gpus))} peak_mib={','.join(str(use['gpus'][g]) for g in gpus)} "
                    f"secs={use['last'] - use['first']:.0f}"
                )
                if key in children:
                    _log(
                        directory,
                        f"🔎 child {key} {usage} how={'+'.join(sorted(use['how'])).replace(' ', '_')}",
                    )
                else:
                    running_tests = ";".join(use["running"]) or "-"
                    _log(directory, f"🔎 orphan pid={key} {usage} running={running_tests} cmd={use['cmd']}")
            time.sleep(max(0.5, INTERVAL - (time.time() - now)))


def _bucket(n):
    return "cpu_only" if n == 0 else "1" if n == 1 else "2" if n == 2 else "4" if n <= 4 else "8"


def _entry(tests, key):
    return tests.setdefault(
        key, dict(module=key.split("::")[0], phase="?", secs=0.0, outcome="passed", gpus={}, touched={})
    )


def _child(t, gpu, mib, args):
    """A subprocess's memory on a GPU: use from --min-mib on; below that, as little as a HIP context, only
    "touched"."""
    if mib >= args.min_mib:
        t["gpus"][gpu] = max(t["gpus"].get(gpu, 0), mib)
        t["touched"].pop(gpu, None)
    elif mib >= args.touch_mib and gpu not in t["gpus"]:
        t["touched"][gpu] = max(t["touched"].get(gpu, 0), mib)


ORPHAN = re.compile(r"🔎 orphan pid=(\d+) gpus=(\S+) peak_mib=(\S+) secs=(\d+) running=(\S+) cmd=(.*)$")


def load(args):
    """({test or module: {...}}, orphans, granularity) from the audit directory, or else from the "🔎"
    lines of a job log; later lines about the same test or module add to the earlier ones."""
    tests, orphans, source = {}, {}, args.source
    if os.path.isdir(source):
        for path in glob.glob(os.path.join(source, "tests-*.jsonl")):
            for line in open(path, errors="replace"):
                try:
                    r = json.loads(line)
                except ValueError:
                    continue
                t = _entry(tests, r["test"])
                t.update(phase=r["phase"], secs=r["end"] - r["start"], outcome=r["outcome"])
                visible = (r.get("visible") or "").split(",")
                for d, use in r["devices"].items():
                    d = int(d)
                    gpu = int(visible[d]) if d < len(visible) and visible[d].isdigit() else d
                    # The peak is unknown when the test stayed below an earlier test's.
                    t["gpus"][gpu] = max(t["gpus"].get(gpu, 0), use.get("peak_mib") or 0.1)
        procs = os.path.join(source, "procs.jsonl")
        for line in open(procs, errors="replace") if os.path.exists(procs) else []:
            try:
                rows = json.loads(line)["p"]
            except ValueError:
                continue
            for pid, parent, gpu, mib, test, *_ in rows:
                if test and pid != parent:
                    _child(_entry(tests, test), gpu, mib, args)
        log, granularity = os.path.join(source, "log.txt"), "per test"
    else:
        log, granularity = source, "per module (from the job log)"
    for line in open(log, errors="replace") if os.path.exists(log) else []:
        m = ORPHAN.search(line)
        if m:
            orphans[int(m.group(1))] = dict(
                gpus=dict(zip(map(int, m.group(2).split(",")), map(float, m.group(3).split(",")))),
                secs=int(m.group(4)),
                running=m.group(5),
                cmd=m.group(6).strip(),
            )
        if granularity == "per test":
            continue
        m = re.search(
            r"🔎 (\w+) (\S+) (\S+) tests=(\d+) secs=(\d+) gpu_tests=(\d+) gpus=(\S+) peak_mib=(\d+)", line
        )
        if m and m.group(1) not in ("child", "orphan"):
            t = _entry(tests, m.group(3))
            t.update(phase=m.group(1), secs=float(m.group(5)), tests=int(m.group(4)))
            for g in m.group(7).split(","):
                if g.isdigit():
                    t["gpus"][int(g)] = max(t["gpus"].get(int(g), 0), float(m.group(8)))
            continue
        m = re.search(r"🔎 child (\S+) gpus=(\S+) peak_mib=(\S+)", line)
        if m:
            name = m.group(1)
            # Unit tests have one line per module, tests/trainer one per test.
            t = _entry(tests, name if name.startswith("tests/trainer/") else name.split("::")[0])
            for g, mib in zip(m.group(2).split(","), m.group(3).split(",")):
                _child(t, int(g), float(mib), args)
    return tests, orphans, granularity


def analyze(args):
    tests, orphans, granularity = load(args)
    if not tests:
        print(f"No audit records in {args.source}")
        return
    modules = collections.OrderedDict()
    for name, t in sorted(tests.items(), key=lambda kv: -kv[1]["secs"]):
        m = modules.setdefault(
            t["module"],
            dict(phases=set(), tests=0, secs=0.0, gpu_tests=0, need=0, gpus=set(), touched=set(), peak=0.0),
        )
        m["phases"].add(t["phase"])
        m["tests"] += t.get("tests", 1)
        m["touched"] |= set(t["touched"])
        m["secs"] += t["secs"]
        if "skipped" in t["outcome"] and not t["gpus"]:
            continue
        if t["gpus"]:
            m["gpu_tests"] += 1
        m["need"] = max(m["need"], len(t["gpus"]))
        m["gpus"] |= set(t["gpus"])
        m["peak"] = max([m["peak"]] + list(t["gpus"].values()))
    out = args.out or (args.source if os.path.isdir(args.source) else ".")
    with open(os.path.join(out, "modules.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "module",
                "phases",
                "tests",
                "secs",
                "gpu_tests",
                "gpus_needed",
                "class",
                "gpus_seen",
                "gpus_touched_only",
                "peak_mib",
            ]
        )
        for name, m in sorted(modules.items(), key=lambda kv: -kv[1]["secs"]):
            w.writerow(
                [
                    name,
                    "+".join(sorted(m["phases"])),
                    m["tests"],
                    round(m["secs"]),
                    m["gpu_tests"],
                    m["need"],
                    _bucket(m["need"]),
                    " ".join(map(str, sorted(m["gpus"]))),
                    " ".join(map(str, sorted(m["touched"] - m["gpus"]))),
                    round(m["peak"]),
                ]
            )
    with open(os.path.join(out, "tests.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["test", "phase", "secs", "outcome", "gpus", "peak_mib_per_gpu", "touched_only_mib"])
        for name, t in sorted(tests.items()):
            gpus = sorted(t["gpus"])
            peaks = " ".join(str(round(t["gpus"][g])) for g in gpus)
            touched = " ".join(f"{g}:{round(v)}" for g, v in sorted(t["touched"].items()))
            w.writerow(
                [
                    name,
                    t["phase"],
                    round(t["secs"], 1),
                    t["outcome"],
                    " ".join(map(str, gpus)),
                    peaks,
                    touched,
                ]
            )

    print(
        f"## Test GPU audit ({len(tests)} records, {granularity}; a subprocess uses a GPU from "
        f"{args.min_mib:g} MiB on it, and only touches it from {args.touch_mib:g} MiB)\n"
    )
    by = collections.defaultdict(lambda: [0, 0.0])
    for m in modules.values():
        for phase in m["phases"]:
            by[(phase, _bucket(m["need"]))][0] += 1
            by[(phase, _bucket(m["need"]))][1] += m["secs"] / len(m["phases"])
    print("| phase | class | modules | test seconds |\n|---|---|---|---|")
    for (phase, cls), (n, secs) in sorted(by.items()):
        print(f"| {phase} | {cls} | {n} | {secs:.0f} |")
    print(
        "\nModules whose placement does not match their need (serial with ≤1 GPU, or GPU phases with none):\n"
    )
    print("| module | phase | class | test seconds | GPUs seen | peak MiB |\n|---|---|---|---|---|---|")
    for name, m in sorted(modules.items(), key=lambda kv: -kv[1]["secs"]):
        cls = _bucket(m["need"])
        if ("serial" in m["phases"] and cls in ("cpu_only", "1")) or (
            m["phases"] & {"parallel", "model"} and cls == "cpu_only"
        ):
            print(
                f"| {name} | {'+'.join(sorted(m['phases']))} | {cls} | {m['secs']:.0f} | "
                f"{' '.join(map(str, sorted(m['gpus']))) or '-'} | {m['peak']:.0f} |"
            )
    print(
        "\nLargest GPU memory per test:\n\n| test | phase | GPUs | peak MiB on one GPU |\n|---|---|---|---|"
    )
    top = sorted(tests.items(), key=lambda kv: -max(kv[1]["gpus"].values(), default=0))[: args.top]
    for name, t in top:
        if t["gpus"]:
            print(f"| {name} | {t['phase']} | {len(t['gpus'])} | {max(t['gpus'].values()):.0f} |")
    print("\nGPU memory no test owns (orphans; look for missed attribution):\n")
    print("| pid | GPUs | peak MiB | seconds | tests running | command |\n|---|---|---|---|---|---|")
    for pid, o in sorted(orphans.items(), key=lambda kv: -max(kv[1]["gpus"].values())):
        gpus = sorted(o["gpus"])
        print(
            f"| {pid} | {' '.join(map(str, gpus))} | {' '.join(str(round(o['gpus'][g])) for g in gpus)} | "
            f"{o['secs']} | {o['running'][:150]} | {o['cmd'][:120]} |"
        )
    print(
        "\nIn-process use counts any allocation; a peak of 0 means the test stayed below an earlier test's "
        f"peak in that process. modules.csv and tests.csv are in {out}"
    )


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("sample").add_argument("dir")
    report = sub.add_parser("analyze")
    report.add_argument("source")
    report.add_argument("--out")
    report.add_argument(
        "--min-mib", type=float, default=2048, help="subprocess memory that counts as GPU use"
    )
    report.add_argument(
        "--touch-mib", type=float, default=256, help="subprocess memory that counts as touched"
    )
    report.add_argument("--top", type=int, default=20)
    args = parser.parse_args()
    if args.command == "sample":
        sample(args.dir)
    else:
        analyze(args)


if __name__ == "__main__":
    main()
