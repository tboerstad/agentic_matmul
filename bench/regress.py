#!/usr/bin/env python3
"""Speed check of a change: does any shape get slower than with an older version?

    python bench/regress.py origin/main              # the working tree against main
    python bench/regress.py 94366c1 origin/main      # one commit against another
    python bench/regress.py origin/main --pack k.tgz # build only, to run elsewhere

Run it for every change to a kernel, to the dispatch or to a gate, on the whole
shape set. The shapes a change is aimed at get their own timing. This check is
for all the others:

- round: every M, N, K out of 32 to 512 in powers of two. A gate tuned on random
  sizes hardly ever sees N a multiple of 32 or 64, where kernels with matching
  tiles are at their best.
- edge: one more or one less than a round size.
- deep: 16 to 100 columns with a deep K, and large products. An edit to a shared
  function changes how the compiler lays out the kernels around it, also for
  shapes that never run the new code.
- short: K 4 to 20 over a few M and N. Each kernel for a short K has its own limit.
- grid: the 40 shapes of the SOL and competitor reports.

`--random N --seed S` adds random sizes. Compare with a build that is some weeks
old now and then, since many small losses under the limit add up.

How it times: the old build, a copy of the old build (the control) and the new
build stay loaded side by side and take turns of about 20 ms in random order,
the others stopped. Every shape and dtype gets a short look. What reads under
0.96 of the old speed is timed again in four passes of fresh processes, together
with a few others, and in eight more when two of the four stay under 0.96. It
counts as SLOWER when the median stays under 0.96, at least 0.03 under the
control, and more than half of the passes agree. The exit code is 1 then, and 2
when a build crashed, with the shape named.
Leave the machine idle meanwhile. It takes about 7 minutes per dtype on 4
cores, and the builds a few minutes each.
"""
import argparse, itertools, json, os, random, re, shutil, signal, statistics as st, subprocess, sys, tarfile, tempfile, time
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
DTYPES = ["f64", "f32", "bf16", "f16"]
LIMIT, MARGIN = 0.96, 0.03
RUNTIME = ["libAsyncRTRuntimeGlobals.so", "libKGENCompilerRTShared.so", "libLLVMSupport.so", "libMSupportGlobals.so"]

GRID = """1x11008x2048 96x11008x2048 512x512x512 1024x1024x1024 2048x2048x2048 512x4096x4096 256x11008x2048
512x11008x2048 512x2048x11008 128x128x128 256x256x256 384x384x384 512x128x512 512x11007x2048 300x300x300 320x320x320
1589x1174x5840 202x750x2167 475x345x2643 653x238x84 2163x524x1433 229x24x167 133x71x30 33x722x1907 334x384x6690
597x450x140 18x85x7562 28x986x54 18x3012x26 10x2847x2721 3106x65x8172 69x368x1133 332x8180x58 56x126x176
240x1717x1559 377x87x72 12x5233x19 427x148x965 845x459x1159 1171x634x671""".split()


def shape_set(extra, seed):
    """The shapes as a dict from "MxNxK" to the group it came from."""
    out = {}
    for s in GRID:
        out[s] = "grid"
    for m, n, k in itertools.product([32, 64, 128, 256, 512], repeat=3):
        out.setdefault(f"{m}x{n}x{k}", "round")
    for m, n, k in [(1024, 128, 256), (1024, 192, 256), (1024, 256, 128), (400, 192, 700), (150, 192, 300), (384, 192, 384),
                    (384, 320, 384), (192, 640, 192), (192, 192, 192), (96, 96, 96), (320, 128, 320), (640, 256, 640)]:
        out.setdefault(f"{m}x{n}x{k}", "round")
    for a in (64, 128, 256):
        for d in (-1, 1):
            for m, n, k in [(a + d, a, a), (a, a + d, a), (a, a, a + d), (a + d, a + d, a + d)]:
                out.setdefault(f"{m}x{n}x{k}", "edge")
    for m, n, k in itertools.product([1000, 3000], [16, 48, 65, 100], [1024, 4096, 8000]):
        out.setdefault(f"{m}x{n}x{k}", "deep")
    for s in ["2048x65x4096", "1500x64x8000", "3000x1000x1000", "1000x3000x300", "700x2000x3000"]:
        out.setdefault(s, "deep")
    # Every kernel for a short K has its own limits in K.
    for m, n, k in itertools.product([16, 54, 200], [53, 128], [4, 8, 11, 12, 14, 20]):
        out.setdefault(f"{m}x{n}x{k}", "short")
    r = random.Random(seed)
    for _ in range(extra):
        m, n, k = (int(round(2 ** r.uniform(lo, hi))) for lo, hi in ((1, 11), (3, 11.5), (3, 11.5)))
        out.setdefault(f"{m}x{n}x{k}", "random")
    return out


def source(commit, one_core):
    """A copy of the package at a commit, or of the working tree for None."""
    src = tempfile.mkdtemp(prefix="regress_")
    root = os.path.dirname(HERE)
    if commit is None:
        shutil.copytree(os.path.join(root, "matmul"), os.path.join(src, "matmul"))
    else:
        tar = subprocess.run(["git", "archive", commit, "matmul"], cwd=root, check=True, stdout=subprocess.PIPE).stdout
        subprocess.run(["tar", "x", "-C", src], input=tar, check=True)
    if one_core:
        for f in os.listdir(os.path.join(src, "matmul")):
            p = os.path.join(src, "matmul", f)
            if f.endswith(".mojo"):
                text = open(p).read()
                open(p, "w").write(text.replace("num_physical_cores()", "(1)"))
    return src


def build(job):
    """Compile bench/regress_calls.mojo for one version and dtype. Returns the
    errors, or an empty string."""
    src, dtype, out, target = job
    cmd = ["mojo", "build", "-D", "DTYPE=" + dtype] + (["--target-cpu", target] if target else [])
    p = subprocess.run(cmd + ["-I", src, os.path.join(HERE, "regress_calls.mojo"), "-o", out], capture_output=True, text=True)
    return p.stderr if p.returncode else ""


class Died(Exception):
    """A build that crashed on a shape."""


class Child:
    """One build with one shape loaded, stopped except during its turns."""

    def __init__(self, path, shape, dtype, env, pin):
        cmd = (["taskset", "-c", pin] if pin else []) + [f"{path}_{dtype}"] + shape.split("x")
        self.err = tempfile.TemporaryFile()
        # In a session of its own: when the shell that started this script in the
        # background exits, the system hangs up a process group with stopped members.
        self.p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.err, text=True, env=env, start_new_session=True)
        self.name = f"{os.path.basename(path)} {dtype} {shape}"
        if self.p.stdout.readline().strip() != "ready":
            self.died()
        self.p.send_signal(signal.SIGSTOP)

    def died(self):
        code = self.p.wait()
        self.err.seek(0)
        said = self.err.read().decode(errors="replace").strip()[-2000:]
        raise Died(f"CRASHED {self.name} (code {code}. -4: an instruction this CPU lacks, check --target-cpu. -1: hung up from outside)\n{said}")

    def turn(self):
        self.p.send_signal(signal.SIGCONT)
        try:
            self.p.stdin.write("\n")
            self.p.stdin.flush()
            line = self.p.stdout.readline()
        except BrokenPipeError:
            line = ""
        if not line:
            self.died()
        t = float(line)
        self.p.send_signal(signal.SIGSTOP)
        return t

    def close(self):
        self.p.kill()
        self.p.wait()
        self.err.close()


def measure(kit, dtype, shape, rounds, env, pin):
    """Speed of the new build and of the control over the old build, one pair of
    ratios per round, and the old build's time in ns."""
    c = {}
    try:
        for tag, exe in random.sample([("old", "old"), ("ctl", "old"), ("new", "new")], 3):
            c[tag] = Child(os.path.join(kit, exe), shape, dtype, env, pin)
        rows = []
        for _ in range(rounds):
            order = list(c)
            random.shuffle(order)
            t = {tag: c[tag].turn() for tag in order}
            rows.append((t["old"] / t["new"], t["old"] / t["ctl"], t["old"]))
        return rows
    finally:
        for x in c.values():
            x.close()


def middle(rows, i):
    return st.median(r[i] for r in rows)


def check(kit, shapes, dtypes, log, pin):
    env = dict(os.environ)
    lib = os.path.join(kit, "lib")
    if os.path.isdir(lib):
        env["LD_LIBRARY_PATH"] = lib
    units = [(d, s) for d in dtypes for s in shapes]
    random.shuffle(units)
    out = open(log, "w")
    look, began = {}, time.time()
    for i, (d, s) in enumerate(units):
        rows = look[d, s] = measure(kit, d, s, 6, env, pin)
        out.write(json.dumps(dict(step="look", dtype=d, shape=s, group=shapes[s], new=middle(rows, 0), ctl=middle(rows, 1), ns=middle(rows, 2))) + "\n")
        if (i + 1) % 100 == 0:
            print(f"  {i + 1} of {len(units)}, {time.time() - began:.0f} s", flush=True)
    for d in dtypes:
        for g in dict.fromkeys(shapes.values()):
            r = [look[d, s] for s in shapes if shapes[s] == g]
            print(f"{d:5s}{g:7s}{len(r):4d} shapes  new/old {st.geometric_mean(middle(x, 0) for x in r):.3f}  control {st.geometric_mean(middle(x, 1) for x in r):.3f}")
    low = sorted((u for u in units if middle(look[u], 0) < LIMIT), key=lambda u: middle(look[u], 0))
    rest = [u for u in units if u not in set(low)]
    print(f"{len(low)} of {len(units)} read under {LIMIT}, timing them again", flush=True)
    again = low + random.sample(rest, min(10, len(rest)))
    seen = {u: [] for u in again}
    for _ in range(4):
        random.shuffle(again)
        for u in again:
            seen[u].append(measure(kit, *u, 10, env, pin))

    def verdict(u):
        """New and control over old, the number of passes under the limit, and
        whether the shape counts as slower."""
        rows = sum(seen[u], [])
        new, ctl = middle(rows, 0), middle(rows, 1)
        agree = sum(middle(p, 0) < LIMIT for p in seen[u])
        return new, ctl, agree, new < LIMIT and new < ctl - MARGIN and 2 * agree > len(seen[u])

    # Four passes split 2 to 2 on a steady 0.92, and call one shape in a hundred
    # slower that isn't. So whatever half of them put under the limit runs longer.
    close = [u for u in again if verdict(u)[2] >= 2]
    for _ in range(8):
        random.shuffle(close)
        for u in close:
            seen[u].append(measure(kit, *u, 10, env, pin))
    slower = []
    for d, s in sorted(again, key=lambda u: verdict(u)[0]):
        new, ctl, agree, bad = verdict((d, s))
        ns, passes = middle(sum(seen[d, s], []), 2), len(seen[d, s])
        slower += [(d, s)] if bad else []
        out.write(json.dumps(dict(step="again", dtype=d, shape=s, group=shapes[s], new=new, ctl=ctl, agree=agree, passes=passes, slower=bad, ns=ns)) + "\n")
        if new < LIMIT or bad:
            print(f"{'SLOWER' if bad else 'noise ':7s}{d:5s}{s:16s}{shapes[s]:7s} new/old {new:.2f}  control {ctl:.2f}  passes under the limit {agree}/{passes}  old {ns / 1e3:.1f} us")
    print(f"{len(slower)} slower, {time.time() - began:.0f} s, log in {log}")
    return slower


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("old", nargs="?", help="the commit to compare with")
    ap.add_argument("new", nargs="?", help="the commit to check (default: the working tree)")
    ap.add_argument("--dtypes", default="", help="such as f32,bf16; all, or all that are in the kit")
    ap.add_argument("--groups", default="", help="only these groups of shapes, such as round,deep")
    ap.add_argument("--shapes", default="", help="only these shapes, MxNxK with commas")
    ap.add_argument("--random", type=int, default=0, metavar="N", help="add N random shapes")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--one-core", action="store_true", help="build for one core and pin to CPU 0")
    ap.add_argument("--target-cpu", default="", help="passed to mojo build, such as emeraldrapids")
    ap.add_argument("--pack", metavar="FILE", help="build, write binaries, runtime and this script to FILE, and stop")
    ap.add_argument("--kit", metavar="DIR", help="time the binaries of an unpacked --pack file")
    ap.add_argument("--log", default="regress.jsonl")
    a = ap.parse_args()
    if not a.kit and not a.old:
        ap.error("name the commit to compare with, or --kit")
    a.dtypes = a.dtypes or ",".join(d for d in DTYPES if not a.kit or os.path.exists(os.path.join(a.kit, "new_" + d)))

    kit = a.kit or tempfile.mkdtemp(prefix="regress_kit_")
    if not a.kit:
        src = {"old": source(a.old, a.one_core), "new": source(a.new, a.one_core)}
        jobs = [(src[v], d, os.path.join(kit, f"{v}_{d}"), a.target_cpu) for d in a.dtypes.split(",") for v in src]
        with ThreadPoolExecutor(4) as pool:
            errors = [e for e in pool.map(build, jobs) if e]
        for x in src.values():
            shutil.rmtree(x)
        if errors:
            sys.exit("\n".join(x for x in errors[0].splitlines() if "error" in x) or errors[0])
        json.dump(dict(old=a.old, new=a.new or "working tree", one_core=a.one_core), open(os.path.join(kit, "about.json"), "w"))
    if a.pack:
        lib = os.path.join(kit, "lib")
        os.mkdir(lib)
        found = os.path.dirname(re.search(r"=> (\S*libKGENCompilerRTShared\.so)", subprocess.run(["ldd", os.path.join(kit, "new_" + a.dtypes.split(",")[0])], capture_output=True, text=True).stdout)[1])
        for f in RUNTIME:
            shutil.copy(os.path.join(found, f), lib)
        shutil.copy(__file__, kit)
        with tarfile.open(a.pack, "w:gz") as t:
            t.add(kit, "regress_kit")
        print(f"unpack {a.pack} there and run: python3 regress_kit/regress.py --kit regress_kit")
        return
    about = json.load(open(os.path.join(kit, "about.json")))
    model = re.search(r"model\s*:\s*(\d+)\nmodel name\s*:\s*(.*)", open("/proc/cpuinfo").read())
    print(f"{about['new']} against {about['old']}{', one core' if about['one_core'] else ''}, CPU model {model[1]} ({model[2]}), {os.cpu_count()} CPUs")
    shapes = shape_set(a.random, a.seed)
    if a.groups:
        shapes = {s: g for s, g in shapes.items() if g in a.groups.split(",") or g == "random"}
    if a.shapes:
        shapes = {s: shapes.get(s, "named") for s in a.shapes.split(",")}
    try:
        slower = check(kit, shapes, a.dtypes.split(","), a.log, "0" if about["one_core"] else "")
    except Died as e:
        print(e)
        sys.exit(2)
    sys.exit(1 if slower else 0)


if __name__ == "__main__":
    main()
