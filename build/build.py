#!/usr/bin/env python3
"""Build probeflow into bin/ of the directory build.py is run from.

  ./build.py [command | target]... [-- extra Nim options]

targets   probeflow  bin/probeflow  gauge gradient flow with the noise probe (src/qex/probeflow.nim)
          all        every target (the default)
commands  show       print the Nim compiler, QEX, QMP/QIO and the QEX configure options
          test       build, then a small end-to-end check in a temporary directory
          clean      remove bin/ and build/qex-build/ (keeps QEX, QMP/QIO and Nim)
          help       this text

Whatever is missing is fetched or built inside build/ (ignored by git):
  build/nim-<version>/  Nim, if build/findNim finds no Nim >= 2.2 (installed by build/installNim)
  build/qex/            QEX, cloned from $QEX_URL (default https://github.com/jcosborn/qex) at $QEX_REF (default devel)
  build/deps/           QMP and QIO, built by QEX's bootstrap-travis with the mpicc on PATH
  build/qex-build/      the configured QEX build directory and its Nim cache
QEX is reconfigured only when the configure options change. No Nimble packages are needed.

Environment: NIM=/path/to/nim; QEX_DIR=<existing QEX checkout>, QEX_URL, QEX_REF; QMPDIR and QIODIR
(existing installations, both or neither); MPICXX=mpicxx; CPU_ARCH=native (the -march target, e.g.
cascadelake when the build machine is not the compute nodes); PREC=D (default double precision,
PREC=S for single); JOBS=<number of CPUs>. The number of colours is a Nim option: -- -d:nc=2.
Mixed precision is a Nim option too: -- -d:gaugePrecision=S (gauge flow and its measurements in
single, probe in double) or -- -d:probePrecision=S.
Extra Nim options after "--" are passed to every target, e.g.  ./build.py -- -d:defPrec=S
"""

import json
import os
from pathlib import Path
import shlex
import shutil
import socket
import subprocess
import sys
import tempfile
import time

HERE = Path(__file__).resolve().parent  # build/
ROOT = HERE.parent
SOURCES = {"probeflow": ROOT / "src" / "qex" / "probeflow.nim"}
ORDER = ["probeflow"]
QEX_BUILD = HERE / "qex-build"


def say(text):
    print(text, flush=True)


def run(command, cwd=None, env=None):
    say("$ " + " ".join(shlex.quote(str(a)) for a in command))
    subprocess.run([str(a) for a in command], cwd=None if cwd is None else str(cwd),
                   env={**os.environ, **(env or {})}, check=True)


def output(command):
    """Return code and combined text output of a command (Python 3.6 has no capture_output)."""
    out = subprocess.run([str(a) for a in command], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                         universal_newlines=True)
    return out.returncode, out.stdout


def find_nim():
    """Nim from $NIM or build/findNim; install Nim 2.2.12 into build/ if there is none."""
    def found():
        return output([HERE / "findNim"])[1].strip()
    nim = os.environ.get("NIM") or found()
    if not nim:
        say(f"No Nim >= 2.2 found; installing Nim 2.2.12 into {HERE}")
        run([HERE / "installNim", "2.2.12"])
        nim = found()
    if not nim:
        sys.exit("no usable Nim compiler")
    return nim


def version(command):
    text = output(command)[1]
    return text.splitlines()[0] if text else "unknown"


def tool(name, variable):
    path = shutil.which(os.environ.get(variable, name))
    if path is None:
        sys.exit(f"cannot find {os.environ.get(variable, name)}; load your compiler/MPI modules or set {variable}")
    return path


def qex_dir(fetch):
    """An existing checkout from $QEX_DIR, or build/qex (cloned when missing and fetch is set)."""
    if os.environ.get("QEX_DIR"):
        path = Path(os.environ["QEX_DIR"]).expanduser().resolve()
    else:
        path = HERE / "qex"
        if not path.exists() and fetch:
            url = os.environ.get("QEX_URL", "https://github.com/jcosborn/qex")
            run(["git", "clone", "--branch", os.environ.get("QEX_REF", "devel"), url, path])
    if fetch and not (path / "configure").is_file():
        sys.exit(f"{path} is not a QEX checkout (no configure script)")
    return path


def qmp_qio(qex, fetch):
    """QMP and QIO prefixes from $QMPDIR/$QIODIR, or build/deps built by bootstrap-travis."""
    given = [os.environ.get("QMPDIR"), os.environ.get("QIODIR")]
    if any(given):
        if not all(given):
            sys.exit("set both QMPDIR and QIODIR, or neither")
        return [Path(p).expanduser().resolve() for p in given]
    deps = HERE / "deps"
    qmp, qio = deps / "qmp", deps / "qio"
    if fetch and not ((qmp / "lib" / "libqmp.a").exists() and (qio / "lib" / "libqio.a").exists()):
        tool("mpicc", "MPICC")
        deps.mkdir(exist_ok=True)
        run(["sh", qex / "bootstrap-travis"], cwd=deps)
    return qmp, qio


def configure_options(qmp, qio, mpicxx):
    jobs = os.environ.get("JOBS", str(os.cpu_count() or 2))
    prec = os.environ.get("PREC", "D")
    if prec not in ("D", "S"):
        sys.exit("PREC must be D (double) or S (single)")
    nimargs = [f"--parallelBuild:{jobs}", f"-d:defPrec={prec}", f"-d:precision={prec}"]
    return ["ccDef:cpp", f"cpp:{mpicxx}", f"ldpp:{mpicxx}", "cppflagsAlways:-g",
            f"ldppflags:-g -ldl -Wl,-rpath,{qio}/lib", "simd:auto",
            f"cppflagsSpeed:-O3 -march={os.environ.get('CPU_ARCH', 'native')}",
            f"qmpDir:{qmp}", f"qioDir:{qio}", "nimargs:@" + json.dumps(nimargs)]


def configure(qex, nim, options):
    """Run QEX's configure in build/qex-build when it has not been run with these options."""
    QEX_BUILD.mkdir(exist_ok=True)
    stamp = QEX_BUILD / "configure-options.json"
    record = {"qex": str(qex), "nim": nim, "options": options}
    if (QEX_BUILD / "qexconfig.nims").exists() and stamp.exists() and json.loads(stamp.read_text()) == record:
        return
    run([qex / "configure", *options], cwd=QEX_BUILD, env={"NIM": nim})
    stamp.write_text(json.dumps(record, indent=1) + "\n")


def build(targets, extra, nim, bin_dir):
    qex = qex_dir(fetch=True)
    qmp, qio = qmp_qio(qex, fetch=True)
    mpicxx = tool("mpicxx", "MPICXX")
    options = configure_options(qmp, qio, mpicxx)
    configure(qex, nim, options)
    bin_dir.mkdir(exist_ok=True)
    make_env = {"ARGS": " ".join(shlex.quote(a) for a in extra)} if extra else {}
    for t in targets:
        # QEX's make finds program sources in its build directory (regular files only).
        shutil.copyfile(SOURCES[t], QEX_BUILD / SOURCES[t].name)
        say(f"building {t} -> {bin_dir / t}")
        run(["make", t], cwd=QEX_BUILD, env=make_env)
        shutil.copy2(QEX_BUILD / "bin" / t, bin_dir / t)
    code, commit = output(["git", "-C", ROOT, "rev-parse", "--short", "HEAD"])
    commit = commit.strip() if code == 0 else ""
    dirty = output(["git", "-C", ROOT, "diff", "--quiet"])[0] != 0
    code, qexcommit = output(["git", "-C", qex, "rev-parse", "--short", "HEAD"])
    qexcommit = qexcommit.strip() if code == 0 else ""
    lines = [f"built {time.strftime('%F %T')} on {socket.gethostname()}",
             f"compiler {version([nim, '--version'])}",
             f"commit {commit or 'unknown'}{' (with local changes)' if dirty else ''}",
             f"qex {qex} {qexcommit or 'unknown'}",
             f"qmp {qmp}", f"qio {qio}",
             "configure " + " ".join(shlex.quote(o) for o in options)]
    if extra:
        lines.append("extra Nim options " + " ".join(extra))
    (bin_dir / "BUILDINFO").write_text("\n".join(lines) + "\n")
    say("done: " + " ".join(sorted(p.name for p in bin_dir.iterdir())))


def show(nim):
    qex = qex_dir(fetch=False)
    qmp, qio = qmp_qio(qex, fetch=False)
    mpicxx = shutil.which(os.environ.get("MPICXX", "mpicxx")) or "(mpicxx not found)"
    say(f"compiler: {nim} ({version([nim, '--version'])})")
    say(f"qex: {qex}{'' if qex.exists() else ' (to be cloned)'}")
    say(f"qmp: {qmp}\nqio: {qio}")
    say("configure: " + " ".join(shlex.quote(o) for o in configure_options(qmp, qio, mpicxx)))


def test(bin_dir):
    """Flow a random field on 8^3x16 and check the probe's identities."""
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        (tmp / "t.json").write_text(json.dumps({
            "lattice-geometry": [8, 8, 8, 16],
            "probe": {"seed": 7, "groups": [{"source": "z4", "sources": 2},
                                            {"source": "sparse", "spacing": 4, "sources": 2, "max-flow-time": 0.1}]},
            "flows": {"wilson": {"step-sizes": [0.005], "step-size-transition-flow-times": [0.2],
                                 "measurements": ["plaquette", "rectangle", "clover", "topology", "polyakov"]},
                      "rect-c0p125": {"rectangle-coefficient": 0.125, "step-sizes": [0.01],
                                      "step-size-transition-flow-times": [0.1], "measurements": ["plaquette"]}}}))
        say(f"end-to-end check in {tmp}")
        run([bin_dir / "probeflow", "--json=t.json", "--output-dir=./"], cwd=tmp, env={"OMP_NUM_THREADS": "2"})
        flow = [l.split() for l in open(tmp / "wilson_0.log")]
        if len(flow) != 41 or any(len(x) != 10 for x in flow):
            sys.exit(f"wilson_0.log malformed ({len(flow)} lines)")
        probe = [l.split() for l in open(tmp / "probe-wilson_0.log") if not l.startswith("#")]
        a, b, last = {}, {}, {}
        for x in probe:
            if x[0] == "PROBE":
                t, g, k = float(x[1]), int(x[2]), int(x[3])
                a[(t, g, k)] = float(x[4])
                b[(t, g, k)] = float(x[5]) + float(x[6])
                last[g] = max(last.get(g, 0.0), t)
            if x[0] == "EXACT" and float(x[1]) == 0.0 and abs(float(x[2]) - 1.0) > 1e-12:
                sys.exit("exact free A(0) is not 1")
        if any(abs(v - 1.0) > 1e-12 for (t, g, k), v in a.items() if t == 0.0):
            sys.exit("A(0) is not 1 for Z4 noise")
        if abs(last[0] - 0.2) > 1e-9 or abs(last[1] - 0.1) > 1e-9:
            sys.exit(f"groups measured up to the wrong flow time: {last}")
        # B = -(1/4) dA/dt, central differences at eps = 0.005 (error well below 1%)
        worst = 0.0
        for (t, g, k), bv in b.items():
            lo, hi = (round(t - 0.005, 3), g, k), (round(t + 0.005, 3), g, k)
            if lo in a and hi in a and t >= 0.05:
                worst = max(worst, abs(-(a[hi] - a[lo]) / 0.04 - bv) / bv)
        if worst > 0.01:
            sys.exit(f"B = -(1/4) dA/dt violated: relative mismatch {worst:.3g}")
        if not (tmp / "probe-rect-c0p125_0.log").exists():
            sys.exit("rectangle flow output missing")
        say(f"end-to-end check passed (41 FLOW lines; A(0) = 1; groups stop at their max-flow-time; "
            f"B = -(1/4) dA/dt to {worst:.1e})")


def main():
    args = sys.argv[1:]
    targets, commands, extra = [], [], []
    while args:
        a = args.pop(0)
        if a == "--":
            extra = args
            break
        if a == "all":
            targets += ORDER
        elif a in SOURCES:
            targets.append(a)
        elif a in ("show", "test", "clean"):
            commands.append(a)
        elif a in ("help", "-h", "--help"):
            say(__doc__)
            return
        else:
            say(f"unknown target or command: {a}\n{__doc__}")
            sys.exit(2)
    targets = targets or ORDER
    bin_dir = Path.cwd() / "bin"
    if "clean" in commands:
        shutil.rmtree(bin_dir, ignore_errors=True)
        shutil.rmtree(QEX_BUILD, ignore_errors=True)
        say(f"removed {bin_dir} and {QEX_BUILD}")
        if commands == ["clean"]:
            return
    nim = find_nim()
    if "show" in commands:
        show(nim)
        return
    say(f"compiler: {nim} ({version([nim, '--version'])})")
    build(targets, extra, nim, bin_dir)
    if "test" in commands:
        test(bin_dir)


if __name__ == "__main__":
    try:
        main()
    except subprocess.CalledProcessError as error:
        sys.exit(f"failed: {error}")
