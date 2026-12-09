#!/usr/bin/env python3
"""Build probeflow into bin/ of the directory build.py is run from.

  ./build.py [command | target]... [-- extra Nim options]

targets   probeflow  bin/probeflow  gauge gradient flow with the noise probe (src/qex/probeflow.nim)
          all        every target (the default)
commands  show       print the Nim compiler, QEX, QMP/QIO and the QEX configure options
          test       build, then a small end-to-end check in a temporary directory
          clean      remove bin/ and build/qex-build/ (with GPU set: build/qex-build-<GPU>/; keeps QEX,
                     QMP/QIO and Nim)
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

GPU builds: GPU=hip or GPU=cuda runs the Dirac flows on GPUs (one per MPI rank; see probeflow.nim).
They configure QEX in build/qex-build-<GPU>/, so a CPU build next to them stays as it is, and the
MPI wrapper ($MPICXX) then drives the GPU compiler (OMPI_CXX / MPICH_CXX are set to it):
  GPU=hip   hipcc ($HIPCC); GPU_ARCH = the --offload-arch, default: what amdgpu-arch reports.
  GPU=cuda  nvcc ($NVCC) through build/nvcc-wrap, which hands host-only options to the host
            compiler ($CUDA_HOST_CXX, default g++, which must be one the CUDA version supports);
            GPU_ARCH = the -arch, default sm_80 (A100).
The GPU binary still goes to bin/probeflow, so build it from its own directory when a CPU build
should stay next to it. Then ./build.py test also compares the GPU and CPU Dirac flows on one rank.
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
MODULES = [ROOT / "src" / "qex" / m for m in ("devfield.nim", "devdirac.nim")]  # imported by probeflow
ORDER = ["probeflow"]
GPU = os.environ.get("GPU", "")
if GPU not in ("", "hip", "cuda"):
    sys.exit("GPU must be hip or cuda (or unset for a CPU build)")
QEX_BUILD = HERE / ("qex-build-" + GPU if GPU else "qex-build")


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


def gpu_arch():
    """The GPU target: $GPU_ARCH, else sm_80 for CUDA or the first GPU amdgpu-arch reports."""
    if os.environ.get("GPU_ARCH"):
        return os.environ["GPU_ARCH"]
    if GPU == "cuda":
        return "sm_80"
    for probe in ("amdgpu-arch", "/opt/rocm/llvm/bin/amdgpu-arch", "offload-arch", "/opt/rocm/bin/offload-arch"):
        path = shutil.which(probe)
        if path:
            arch = output([path])[1].split()
            if arch and arch[0].startswith("gfx"):
                return arch[0]
    sys.exit("set GPU_ARCH (e.g. gfx1201 or gfx90a): amdgpu-arch found no GPU")


def gpu_env():
    """Environment for configure and make: the MPI wrapper calls the GPU compiler."""
    if GPU == "hip":
        cxx = tool("hipcc", "HIPCC")
    elif GPU == "cuda":
        cxx = str(HERE / "nvcc-wrap")
    else:
        return {}
    return {"OMPI_CXX": cxx, "MPICH_CXX": cxx, "PF_GPU_ARCH": gpu_arch()}


def configure_options(qmp, qio, mpicxx):
    jobs = os.environ.get("JOBS", str(os.cpu_count() or 2))
    prec = os.environ.get("PREC", "D")
    if prec not in ("D", "S"):
        sys.exit("PREC must be D (double) or S (single)")
    nimargs = [f"--parallelBuild:{jobs}", f"-d:defPrec={prec}", f"-d:precision={prec}"]
    speed = f"-O3 -march={os.environ.get('CPU_ARCH', 'native')}"  # with CUDA, nvcc-wrap hands it to the host compiler
    if GPU:
        nimargs.append(f"-d:gpu={GPU}")
    if GPU == "hip":
        speed += f" --offload-arch={gpu_arch()}"
    return ["ccDef:cpp", f"cpp:{mpicxx}", f"ldpp:{mpicxx}", "cppflagsAlways:-g",
            f"ldppflags:-g -ldl -Wl,-rpath,{qio}/lib", "simd:auto",
            f"cppflagsSpeed:{speed}",
            f"qmpDir:{qmp}", f"qioDir:{qio}", "nimargs:@" + json.dumps(nimargs)]


def configure(qex, nim, options):
    """Run QEX's configure in build/qex-build when it has not been run with these options."""
    QEX_BUILD.mkdir(exist_ok=True)
    stamp = QEX_BUILD / "configure-options.json"
    record = {"qex": str(qex), "nim": nim, "options": options, "env": gpu_env()}
    if (QEX_BUILD / "qexconfig.nims").exists() and stamp.exists() and json.loads(stamp.read_text()) == record:
        return
    run([qex / "configure", *options], cwd=QEX_BUILD, env={"NIM": nim, **gpu_env()})
    stamp.write_text(json.dumps(record, indent=1) + "\n")


def build(targets, extra, nim, bin_dir):
    qex = qex_dir(fetch=True)
    qmp, qio = qmp_qio(qex, fetch=True)
    mpicxx = tool("mpicxx", "MPICXX")
    options = configure_options(qmp, qio, mpicxx)
    configure(qex, nim, options)
    bin_dir.mkdir(exist_ok=True)
    make_env = {"ARGS": " ".join(shlex.quote(a) for a in extra)} if extra else {}
    make_env.update(gpu_env())
    for t in targets:
        # QEX's make finds program sources in its build directory (regular files only), and Nim
        # finds the modules they import next to them.
        shutil.copyfile(SOURCES[t], QEX_BUILD / SOURCES[t].name)
        for m in MODULES:
            shutil.copyfile(m, QEX_BUILD / m.name)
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
    if GPU:
        lines.append(f"gpu {GPU} {gpu_env()['PF_GPU_ARCH']} compiler {gpu_env()['OMPI_CXX']}")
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
    test_chebyshev(bin_dir)
    if GPU:
        test_gpu(bin_dir)


def test_chebyshev(bin_dir):
    """Static HISQ Dirac probe on a random 8^3x16 field: the Chebyshev moments against RK3 with the same
    noise. RK3 differs from them by its step error, which must fall as eps^3, and Richardson's
    extrapolation of two step sizes must agree with them closely."""
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        base = {"operator": "dslash-squared", "action": "hisq", "bc": "pppa", "measurements": ["plaquette"],
                "step-sizes": [0.01], "step-size-transition-flow-times": [2.0]}
        (tmp / "t.json").write_text(json.dumps({
            "lattice-geometry": [8, 8, 8, 16],
            "probe": {"seed": 7, "groups": [{"source": "z4", "sources": 2},
                                            {"source": "z4", "sources": 1, "max-flow-time": 0.5}]},
            "flows": {"dirac-cheb": {**base, "method": "chebyshev"},
                      "dirac-e1": {**base, "method": "rk3"},
                      "dirac-e2": {**base, "method": "rk3", "step-sizes": [0.005]}}}))
        say(f"Chebyshev check in {tmp}")
        run([bin_dir / "probeflow", "--json=t.json", "--output-dir=./"], cwd=tmp, env={"OMP_NUM_THREADS": "2"})

        def read(name, cheb):
            out = {}
            for l in open(tmp / name):
                if l.startswith("PROBE"):
                    x = l.split()
                    v = [float(y) for y in x[4:]]
                    out[(float(x[1]), x[2], x[3])] = v if cheb else [v[0], v[1] + v[2], v[3]]
            return out
        c, e1, e2 = read("probe-dirac-cheb_0.log", True), read("probe-dirac-e1_0.log", False), read("probe-dirac-e2_0.log", False)
        if set(c) != set(e1) or not set(c) <= set(e2) or not c:
            sys.exit("Chebyshev and RK3 runs wrote different flow times or sources")
        ratio, rich = [], 0.0
        for key, v in c.items():
            if key[0] < 0.1:
                continue
            for j in range(3):
                d1, d2 = e1[key][j] - v[j], e2[key][j] - v[j]
                ratio.append(d1 / d2)
                rich = max(rich, abs((8 * e2[key][j] - e1[key][j]) / 7 - v[j]) / abs(v[j]))
        if not all(7.5 < r < 8.5 for r in ratio):
            sys.exit(f"RK3 - Chebyshev does not fall as eps^3: ratios {min(ratio):.3g} .. {max(ratio):.3g}")
        if rich > 1e-7:
            sys.exit(f"Richardson extrapolation of RK3 differs from the Chebyshev moments by {rich:.3g}")
        say(f"Chebyshev check passed (RK3 - Chebyshev falls as eps^3: ratio {min(ratio):.3f} .. {max(ratio):.3f}; "
            f"Richardson = Chebyshev to {rich:.1e})")


def test_gpu(bin_dir):
    """Staggered and HISQ Dirac flows of a random field on one rank, RK3 and Chebyshev: GPU against CPU.
    The Chebyshev runs estimate the spectral bound on each device, so they agree to rounding of b."""
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        flow = {"operator": "dslash-squared", "bc": "pppa", "step-sizes": [0.05],
                "step-size-transition-flow-times": [0.3], "measurements": ["plaquette"], "method": "rk3"}
        cheb = {**flow, "method": "chebyshev", "step-size-transition-flow-times": [2.0]}
        (tmp / "t.json").write_text(json.dumps({
            "lattice-geometry": [8, 8, 8, 16],
            "probe": {"seed": 7, "groups": [{"source": "z4", "sources": 5}]},
            "flows": {"dirac": flow, "dirac-hisq": {**flow, "action": "hisq"},
                      "dirac-cheb": cheb, "dirac-hisq-cheb": {**cheb, "action": "hisq"}}}))
        say(f"GPU check in {tmp}")
        for device in ("cpu", "gpu"):
            (tmp / device).mkdir()
            run([bin_dir / "probeflow", "--json=t.json", f"--output-dir={device}/", f"--device={device}"],
                cwd=tmp, env={"OMP_NUM_THREADS": "2"})
        worst = 0.0
        for name in ("probe-dirac_0.log", "probe-dirac-hisq_0.log", "probe-dirac-cheb_0.log", "probe-dirac-hisq-cheb_0.log"):
            rows = {d: [l.split() for l in open(tmp / d / name) if l.startswith("PROBE")] for d in ("cpu", "gpu")}
            if len(rows["cpu"]) != len(rows["gpu"]) or not rows["cpu"]:
                sys.exit(f"{name}: CPU and GPU runs measured different probes")
            for x, y in zip(rows["cpu"], rows["gpu"]):
                for u, v in zip(x[4:], y[4:]):
                    worst = max(worst, abs(float(u) - float(v)) / max(abs(float(u)), 1e-300))
        if worst > 1e-11:
            sys.exit(f"GPU and CPU Dirac flows differ: relative difference {worst:.3g}")
        say(f"GPU check passed (staggered and HISQ Dirac flows, RK3 and Chebyshev, GPU = CPU to {worst:.1e})")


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
