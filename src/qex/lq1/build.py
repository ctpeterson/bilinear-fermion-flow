#!/usr/bin/env python3
"""Configure and build probeflow (CPU) against a QEX checkout, using the loaded modules.

Example on LQ1:
  module load <the GNU compiler and Open MPI modules QMP and QIO were built with>
  export QEX_DIR=/path/to/milc-qcd/qex          # checkout with src/alphas
  export QMPDIR=/path/to/qmp QIODIR=/path/to/qio
  python3 src/qex/lq1/build.py

QEX_DIR must be the milc-qcd QEX fork: probeflow imports src/alphas/alphas.nim
for reading configurations, as alphasflow does. QMP and QIO must use the same MPI
as MPICXX. Nim must be on PATH (tested with 2.2.12), with QEX's Nimble
dependencies installed (`nimble install -d` in QEX if needed). This script
downloads nothing.

Environment overrides: NIM=nim, MPICXX=mpicxx, CPU_ARCH=cascadelake, JOBS=2,
BUILD_DIR=<this repository>/lq1, QEX_DIR, QMPDIR, QIODIR.
The CPU target is LQ1's Cascade Lake, even when building on another login node;
set CPU_ARCH=native to build for the machine you are on.

Output: <BUILD_DIR>/bin/probeflow, with qexconfig.nims, nimcache and build.log
in <BUILD_DIR>/cpu. Rebuild with this script, or `make -C <BUILD_DIR>/cpu probeflow`
in the same module environment after copying an edited probeflow.nim there.
"""

import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys


def find_qex():
    """Validate QEX_DIR: a QEX checkout that also carries the alphas sources."""
    if not os.environ.get("QEX_DIR"):
        raise ValueError("Set QEX_DIR to the milc-qcd/qex checkout (the one with src/alphas).")
    directory = Path(os.environ["QEX_DIR"]).expanduser().resolve()
    for name in ("configure", "qex.nimble", "src/alphas/alphas.nim"):
        if not (directory / name).is_file():
            raise ValueError(f"{directory} has no {name}; QEX_DIR must be the milc-qcd/qex checkout.")
    return directory


def tool(variable, default):
    """Resolve an executable, allowing the loaded toolchain to supply its location."""
    name = os.environ.get(variable, default)
    path = shutil.which(name)
    if path is None:
        raise ValueError(f"Cannot find {name}; load its module or set {variable}.")
    return path


def run(command, directory, log):
    """Stream combined compiler output to the terminal and the build log."""
    heading = "$ " + " ".join(shlex.quote(arg) for arg in command) + "\n"
    print(heading, end="", flush=True)
    log.write(heading)
    with subprocess.Popen(command, cwd=directory, stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT, universal_newlines=True, errors="replace") as process:
        for line in process.stdout:
            print(line, end="", flush=True)
            log.write(line)
        if process.wait():
            raise subprocess.CalledProcessError(process.returncode, command)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.parse_args()
    script_dir = Path(__file__).resolve().parent
    source = script_dir.parent / "probeflow.nim"
    repository = script_dir.parents[2]
    qex_dir = find_qex()
    build_dir = Path(os.environ.get("BUILD_DIR", repository / "lq1")).expanduser().resolve()
    libraries = {}
    for name in ("qmp", "qio"):
        variable = name.upper() + "DIR"
        if not os.environ.get(variable):
            parser.error(f"Set {variable} to the {name.upper()} installation for the loaded MPI.")
        path = Path(os.environ[variable]).expanduser().resolve()
        if not (path / "include" / f"{name}.h").is_file():
            parser.error(f"Missing {path}/include/{name}.h")
        libraries[name] = path
    jobs = int(os.environ.get("JOBS", "2"))
    if jobs < 1:
        parser.error("JOBS must be positive.")
    nim, mpicxx = tool("NIM", "nim"), tool("MPICXX", "mpicxx")
    os.environ["NIM"] = nim
    directory = build_dir / "cpu"
    directory.mkdir(parents=True, exist_ok=True)
    (build_dir / "bin").mkdir(exist_ok=True)
    (build_dir / ".gitignore").write_text("*\n")
    # QEX finds program sources by searching the build directory (regular files only).
    shutil.copyfile(source, directory / "probeflow.nim")
    flags = [f"--parallelBuild:{jobs}", "-d:defPrec=D"]
    options = ["ccDef:cpp", f"cpp:{mpicxx}", f"ldpp:{mpicxx}", "cppflagsAlways:-g",
               f"ldppflags:-g -ldl -Wl,-rpath,{libraries['qio']}/lib",
               "simd:auto", f"cppflagsSpeed:-O3 -march={os.environ.get('CPU_ARCH', 'cascadelake')}"]
    options += [f"{name}Dir:{path}" for name, path in libraries.items()]
    options.append("nimargs:@" + json.dumps(flags))
    print(f"Building probeflow; log: {directory / 'build.log'}", flush=True)
    with (directory / "build.log").open("w", buffering=1) as log:
        log.write(f"{datetime.now().isoformat()}\nModules: {os.environ.get('LOADEDMODULES', '(not recorded)')}\n")
        for command in ([nim, "--version"], [mpicxx, "--version"]):
            run(command, directory, log)
        run([str(qex_dir / "configure"), *options], directory, log)
        run(["make", "probeflow"], directory, log)
    link = build_dir / "bin" / "probeflow"
    if link.is_symlink() or link.exists():
        link.unlink()
    link.symlink_to("../cpu/bin/probeflow")
    print(f"Build complete: {link}")


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, subprocess.CalledProcessError) as error:
        sys.exit(str(error))
