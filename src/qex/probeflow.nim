## Noise-probe flow
##
## Gauge gradient flow (Wilson, or a rectangle flow with plaquette coefficient
## 1 - 8 c1 and rectangle coefficient c1; the same CPU integrator and
## measurements as alphasflow) together with a noise probe: a colour vector
## in the fundamental representation that starts as Z4 noise and is evolved by
## the covariant heat equation in the flowed links,
##
##   d chi/dt = Delta[V_t] chi,
##   Delta chi(x) = sum_mu [ V_mu(x) chi(x+mu) + V_mu(x-mu)^dag chi(x-mu) - 2 chi(x) ].
##
## This is Luescher's flow equation for fermions (JHEP 04 (2013) 123) applied to
## a noise field. No Dirac operator is inverted. Per point and colour,
##
##   A(t) = <|chi_t|^2>,
##   B(t) = -(1/4) dA/dt = (1/2) sum_mu <|V_mu(x) chi_t(x+mu) - chi_t(x)|^2>,
##   d_P(t) = 8 t B / A          (4 for the free field in infinite volume),
##   g2_P(t) = 8 pi^2/(3 C_F) [ d_P(t) - d_P^free(t) ],  C_F = (Nc^2-1)/(2 Nc).
##
## The exact free values for the finite lattice (continuous flow time) are
## printed at every flow time. Optionally ("free-probe": true) the same noise is
## also evolved with unit links. Subtracting that free probe and adding back the
## exact free value cancels the noise of the free part only when the links are
## close to the identity (smooth or gauge-fixed fields); on configurations that
## are not gauge fixed the two probes' noise is uncorrelated and the subtraction
## adds variance, so it is off by default.
##
## JSON "probe" section (all optional): "seed" (default 987654321; the RNG seed
## is seed + 1000*configuration), "free-probe" (default false), and either one
## source group given by the keys below, or "groups": a list of such groups.
## All groups share one gauge flow. Keys of a group:
##   "source": "z4" (default; Z4 noise on every site) or "sparse" (Z4 noise only
##     on a grid of spacing "spacing", with a random offset per source; sources on
##     different grid points barely overlap once spacing >~ 2 sqrt(8t));
##   "spacing": grid spacing for "sparse" (must divide every lattice extent);
##   "sources": number of noise vectors (default 4);
##   "colour-dilution": true puts each vector's noise in one colour only, cycling
##     through the colours (sources must then be a multiple of Nc);
##   "max-flow-time": the group's vectors are evolved and measured only up to this
##     flow time (default: the whole flow), so fine grids can serve small t and
##     coarse grids large t. A grid of spacing d serves flow times up to about
##     d^2/32 (spacing ~ 2 sqrt(8t)); there it cut the per-vector variance of g2_P
##     by 10-30x relative to full-volume Z4 noise on a thermalized beta = 6.0
##     quenched configuration (12^3x24, t <~ 1). For each t, use the group with the
##     finest spacing that still covers it.
## Each source is normalized by its own |eta|^2, so A and B stay per point and colour.
##
## Needs only QEX (no Nimble packages). Usage (same flags as alphasflow):
##   probeflow --json=probe.json --configuration=N --base-filename=ENS --output-dir=DIR/
## reads ENS_N.lat; --gauge-file=PATH reads PATH instead (e.g. MILC's ENS.N.scidac), with N still
## naming the output and seeding the noise. Without either it flows a random regression field, or
## unit links with --unit-links=1 (free-field check against the EXACT lines).
##
## Flows (keys of the JSON "flows" object): "wilson"; "symanzik" (c1 = -1/12); or any
## key starting with "rect", which needs "rectangle-coefficient": c1, e.g.
##   "rect-c0p125": {"rectangle-coefficient": 0.125, ...}.
## Several rectangle flows can be run in one call under different keys.
##
## A key starting with "static" runs the probe in the unflowed links (no gauge flow):
## the gauge analogue of the CDT probe on the raw triangulation. Then
##   A(t) = (1/N) sum_k exp(-2 t lambda_k)  over the eigenvalues lambda_k of -Delta[U],
##   d_P = 4 t <lambda>_t picks up 4 m^2 t from the probe's additive mass, and
##   D(t) = d_P - t d d_P/dt = 8 t^2 (<lambda^2>_t - <lambda>_t^2) = 8 t^2 (C/A - 4 B^2/A^2)
## does not: a constant shift of the spectrum leaves its variance unchanged. Here
##   C(t) = <|Delta chi_t|^2> = -dB/dt
## is measured directly (column C of the probe lines; static flows only), and the
## exact free values C0 and D0 are printed on the EXACT lines. D = 4 for the free
## field in infinite volume. The FLOW line is written once, at t = 0, from the
## configuration as read.
##
## A static flow can instead use the nHYP-smeared links that nHYP-smeared fermions
## see: "smearing": "nhyp" with "nhyp-alpha": [alpha1, alpha2, alpha3] (QEX's
## gauge/hypsmear, U(N) projection, applied to the links as read, without boundary
## or staggered phases), e.g.
##   "static-nhyp": {"smearing": "nhyp", "nhyp-alpha": [0.4, 0.5, 0.5], ...}.
## Unit links smear to unit links, so the free values D0, dP0 are unchanged.
##
## A key starting with "dirac" runs the static Dirac probe: a colour vector that starts
## as Z4 noise and is evolved, in the unflowed links (no gauge flow), by d psi/dt = P psi with
## the massless staggered hops
##
##   D_mu psi(x) = (1/2) eta_mu(x) [ U_mu(x) psi(x+mu) - U_mu(x-mu)^dag psi(x-mu) ],  D = sum_mu D_mu,
##
## and "operator" (required) choosing P:
##   "dslash-squared":  P = D^2 = sum_mu D_mu^2 + sum_{mu<nu} {D_mu, D_nu}  (QEX stagD applied twice);
##   "sum-dmu-squared": P = sum_mu D_mu^2  (D_mu^2 = two-link covariant Laplacian / 4, eta_mu drops out).
## The links get QEX's staggered phases (stagPhase) and the fermion boundary conditions "bc" (four
## characters p|a in the order x y z t, as in the HMC input, e.g. "pppa"), applied after
## the optional nHYP smearing, as in the HMC (hmc/hmcAction, StaggeredSmearing = "HYP"):
##   "dirac-nhyp": {"operator": "dslash-squared", "smearing": "nhyp", "nhyp-alpha": [0.4, 0.5, 0.5],
##                  "bc": "pppa", ...}.
## The columns are those of the static scalar probe, with
##   A(t) = <|psi_t|^2>,  B(t) = -(1/2) Re<psi_t, P psi_t> = -(1/4) dA/dt,  C(t) = <|P psi_t|^2> = -dB/dt,
## and B = sum_mu B_mu split into spatial (mu < nd-1) and temporal parts, with
## B_mu = (1/2) Re<D psi, D_mu psi> for "dslash-squared" and (1/2) |D_mu psi|^2 for "sum-dmu-squared";
## d_psi = 8 t B/A and D = 8 t^2 (C/A - 4 B^2/A^2) as above. The DP lines carry d_psi and
## 4/d_psi - 1. Free values (EXACT lines; the two operators agree for unit links): -P has
## eigenvalues sum_mu sin^2 p_mu with p_mu = (2 pi n + pi [antiperiodic])/L_mu, n = 0..L_mu-1.
## Staggered phases need even extents. "free-probe" is not available for Dirac flows.
##
## "action": "hisq" (default "staggered") makes D the HISQ operator of the MILC ensembles: the
## boundary signs and staggered phases go on the links as read, then QEX's HISQ smearing
## (physics/hisqLinks: fat7, U(3) projection, asqtad fat links F with Lepage term and Naik links N,
## MILC coefficients, Naik epsilon 0) gives
##   D_mu psi(x) = (1/2) [ F_mu(x) psi(x+mu) - F_mu(x-mu)^dag psi(x-mu) + N_mu(x) psi(x+3mu) - N_mu(x-3mu)^dag psi(x-3mu) ],
## e.g. "dirac-hisq": {"operator": "dslash-squared", "action": "hisq", "bc": "pppa", ...}. HISQ brings
## its own smearing, so "smearing" must not be given. Free values: -P has eigenvalues
## sum_mu (9/8 sin p_mu - 1/24 sin 3 p_mu)^2.
##
## "method" (Dirac flows): "chebyshev" (default) or "rk3". The links are fixed, so psi_t = exp(t P) eta
## exactly, and A, B, C are <eta, f(P) eta> for f(u) = exp(-2tu), (u/2) exp(-2tu), u^2 exp(-2tu) over the
## eigenvalues u of -P. "chebyshev" expands f in Chebyshev polynomials T_m(Y), Y = 2u/b - 1 with a bound
## b on the spectrum (the coefficients are modified Bessel functions of t b), and measures the moments
## mu_m = <eta, T_m(Y) eta>/|eta|^2 by the recurrence v_{k+1} = 2 Y v_k - v_{k-1}, two moments per
## application of P. This gives every flow time at once with no step error, at a cost that grows as
## sqrt(t_max b) applications of P per source (about 75 to t = 37 and 140 to t = 128 for HISQ) instead
## of four per RK3 step. The step schedule ("step-sizes", "step-size-transition-flow-times") only sets
## the flow times written out, and the MOMENTS lines give any other. The PROBE lines carry A B C: the split
## of B over directions needs psi_t itself and is not computed. "rk3" integrates the flow with the
## low-storage RK3 steps of the schedule and keeps the split (validation). Chebyshev options:
##   "chebyshev-bound": b (default: (1 + margin) x a power-iteration estimate of the largest eigenvalue
##     of -P from source 0, |P x|^2/<x, -P x>), "chebyshev-power-iterations" (default 50),
##   "chebyshev-margin" (default 0.1), "chebyshev-tolerance" (default 1e-12: the series is cut where its
##     tail is below this fraction of the free A at the last flow time, over (t b)^2 for B and C).
## |v_k|^2 <= |eta|^2 holds exactly when b bounds the spectrum; it is checked, and b grows by 1.25 and the
## recurrence restarts if it fails. Needs probe precision D.
##
## GPUs. Built with -d:gpu=hip or -d:gpu=cuda (build.py: GPU=hip|cuda), the Dirac flows with
## "dslash-squared" run on GPUs, one per MPI rank (src/qex/devdirac.nim); QEX still reads the
## configuration, smears, sets the phases and draws the noise on the host. The lattice is split
## over the ranks as QEX splits it ("rank-geometry"). Ranks on one node pass halos through
## inter-process GPU memory (NVLink on NVIDIA nodes), ranks on different nodes through MPI. Every
## rank must see all GPUs of its node, and rank r of a node drives GPU r: under Slurm give the job
## the node's GPUs without binding one GPU to each task (e.g. --gpus-per-node=4, not
## --gpus-per-task=1). A rank that cannot map a neighbour's GPU memory sends that halo through MPI.
## The "GPU" lines on stdout list each rank's GPU, block and halo paths (ipc, node-mpi or mpi).
## Command-line options:
##   --device=cpu          run the Dirac flows on the CPU instead (default gpu)
##   --gpu-aware-mpi=1     hand device memory to MPI for halos between nodes (default 0: staged
##                         through pinned host memory)
##   --ipc=0               send halos within a node through MPI as well
##   --ranks-per-node=N    treat every N consecutive ranks of a node as one node (tests the
##                         between-node path on one machine)
## At t = 0 the GPU's D psi of the first source is compared with QEX's stagD (CHECK line on stdout).
## -d:probeBatch=N sets how many sources share one pass over the links (default 4).
##
## Output, per flow in the JSON file:
##   DIR/<key>_<N>.log        FLOW lines, identical in format to alphasflow
##   DIR/probe-<key>_<N>.log  probe lines (columns listed in its header)
##
## Gauge-flow integrator and measurements: alphasflow (milc-qcd/qex,
## src/alphas/alphasflow.nim), originally by James Osborn and Xiao-Yong Jin,
## extended by Curtis Taylor Peterson.

import qex
import gauge/hypsmear
const
  precision {.strdefine.} = "D"            # -d:precision=S: everything in single precision
  gaugePrecision {.strdefine.} = precision  # -d:gaugePrecision=S|D: gauge field, flow and measurements
  probePrecision {.strdefine.} = precision  # -d:probePrecision=S|D: probe vectors and their links
when precision notin ["D", "S"] or gaugePrecision notin ["D", "S"] or probePrecision notin ["D", "S"]:
  {.error: "precisions must be D or S".}

template newGaugeP(lo: Layout; prec: static string): untyped =
  when prec == "S": lo.newGaugeS() else: lo.newGauge()
template newVectorP(lo: Layout; prec: static string): untyped =
  when prec == "S": lo.ColorVectorS() else: lo.ColorVectorD()
import std/[json, strutils, sequtils, math, random, parseopt, os, times]

const gpuBackend {.strdefine: "gpu".} = ""   # -d:gpu=hip|cuda: Dirac flows on GPUs
when gpuBackend != "":
  import devdirac
  var
    devComm: DevComm
    gpuIpc = true
    gpuAwareMpi = false

const
  maxProbeStep = 0.15  # RK3 stability for the probe needs eps*4*nd < 2.51

type
  FlowKind = enum
    WilsonFlow,
    SymanzikFlow,
    RectangleFlow,
    StaticLinks,
    DiracLinks
  DiracOperator = enum
    DslashSquared,   # D^2 = (sum_mu D_mu)^2 = sum_mu D_mu^2 + sum_{mu<nu} {D_mu, D_nu}
    SumDmuSquared    # sum_mu D_mu^2 only (two-link covariant Laplacian / 4)
  DiracAction = enum
    StaggeredAction, # one-link hops in the (optionally nHYP-smeared) links
    HisqAction       # HISQ fat links and Naik links (MILC coefficients)
  ProbeMethod = enum
    Rk3Method,       # low-storage RK3 steps of the probe flow
    ChebyshevMethod  # Chebyshev moments of P (static links only): no steps, every flow time at once
  ChebSettings = object
    meth: ProbeMethod
    bound: float           # b >= the largest eigenvalue of -P; 0: estimated by power iteration
    powerIterations: int   # power iterations for the estimate
    margin: float          # b = (1 + margin) x the estimate
    tolerance: float       # truncation of the Chebyshev series, relative (see chebOrder)
  MeasurementKind = enum
    Plaquette,
    Clover,
    Rectangle,
    Topology,
    Polyakov

proc toFlowKind(str: string): FlowKind =
  let key = str.toLowerAscii
  if key.startsWith("wilson"): WilsonFlow
  elif key.startsWith("symanzik"): SymanzikFlow
  elif key.startsWith("rect"): RectangleFlow
  elif key.startsWith("static"): StaticLinks
  elif key.startsWith("dirac"): DiracLinks
  else:
    qexError "unsupported flow kind: " & str & " (use wilson, symanzik, rect..., static... or dirac...)"
    WilsonFlow

proc toMeasurementKind(str: string): MeasurementKind =
  case str
  of "plaquette", "Plaquette", "plaq", "Plaq": Plaquette
  of "clover", "Clover", "clov", "Clov": Clover
  of "rectangle", "Rectangle", "rect", "Rect": Rectangle
  of "topology", "Topology", "topo", "Topo": Topology
  of "polyakov", "Polyakov", "poly", "Poly": Polyakov
  else:
    qexError "unsupported measurement kind: " & str
    Plaquette

#[ input: the same command-line and JSON conventions as alphasflow ]#

proc readCMD(): JsonNode =
  ## --key=value flags as JSON, with integers and floats parsed.
  var cmd = initOptParser()
  result = newJObject()
  while true:
    cmd.next()
    case cmd.kind
    of cmdShortOption, cmdLongOption, cmdArgument:
      try: result[cmd.key] = %* parseInt(cmd.val)
      except ValueError:
        try: result[cmd.key] = %* parseFloat(cmd.val)
        except ValueError: result[cmd.key] = %* cmd.val
    of cmdEnd: break

proc readGauge(u: auto; fn: string) =
  if not fileExists(fn): qexError fn & " does not exist"
  if 0 != u.loadGauge(fn): qexError "unable to read " & fn

proc getIntSeq(j: JsonNode): seq[int] = j.getElems.mapIt(it.getInt)
proc getFloatSeq(j: JsonNode): seq[float] = j.getElems.mapIt(it.getFloat)

#[ gauge measurements: the CPU branch of alphasflow ]#

proc gaugeObservables[U](u: seq[U]; meas: seq[MeasurementKind]): array[MeasurementKind, float] =
  let nd = u[0].l.nDim.float
  let nc = u[0][0].nrows.float
  if Plaquette in meas:
    let plq = u.plaq
    let nl = plq.len div 2
    result[Plaquette] = plq[0..<nl].sum + plq[nl..^1].sum
  if Rectangle in meas:
    let rc = GaugeActionCoeffs(rect: -1.0/u[0].l.physVol.float/nd/(nd-1.0))
    result[Rectangle] = rc.gaugeAction1(u)
  if Clover in meas or Topology in meas:
    let f = u.fmunu(1)
    if Clover in meas:
      let (es, et) = f.densityE()
      result[Clover] = (nc-es-et)/nc
    if Topology in meas: result[Topology] = f.topoQ()

proc gaugeLine[U](u: seq[U]; meas: seq[MeasurementKind]; t: float): string =
  ## One FLOW record in alphasflow's format: flow time, then the requested
  ## measurements in order; Polyakov loops take four columns.
  let observables = u.gaugeObservables(meas)
  let nd = u[0].l.nDim
  var output = @["FLOW " & t.formatFloat(ffDecimal, 3)]
  for m in meas:
    if m == Polyakov:
      let geom = u[0].l.physGeom
      var poly = newSeq[type(u.wline @[1])](nd)
      for d in 0..<nd: poly[d] = u.wline repeat(d+1, geom[d])
      let spatial = poly[0..<nd-1].sum / float(nd-1)
      let temporal = poly[^1]
      for x in [spatial.re, spatial.im, temporal.re, temporal.im]:
        output.add x.formatFloat(ffDecimal, 18)
    else:
      output.add observables[m].formatFloat(ffDecimal, 18)
  output.join(" ") & "\n"

#[ exact free probe on the finite lattice ]#

proc diracLambda(p: float; hisq: bool): float =
  ## Free eigenvalue of -D_mu^2 at momentum p: sin^2 p, or (9/8 sin p - 1/24 sin 3p)^2 for HISQ.
  if hisq:
    let s = 1.125*sin(p) - sin(3.0*p)/24.0
    s*s
  else:
    let s = sin(p)
    s*s

proc freeProbe(geom: seq[int]; t: float; dirac = false; periodic: seq[bool] = @[]; hisq = false):
               tuple[a: float, b: seq[float], c: float] =
  ## A0 = prod_mu a_mu with a_mu = (1/L_mu) sum_n exp(-2 t lambda_n), and
  ## B0_mu = (1/2) c_mu prod_{nu != mu} a_nu with c_mu = (1/L_mu) sum_n lambda_n exp(-2 t lambda_n).
  ## Scalar probe (periodic links): lambda_n = phat_n^2 = 4 sin^2(pi n/L_mu). Staggered Dirac probe:
  ## lambda_n = sin^2 p_n with p_n = (2 pi n + pi [antiperiodic])/L_mu, since in free field
  ## D^2 = sum_mu D_mu^2 (the cross terms anticommute) and D_mu^2 is the two-step Laplacian / 4;
  ## HISQ: lambda_n = (9/8 sin p_n - 1/24 sin 3 p_n)^2 (the Naik hop carries the same phase).
  ## Continuous flow time, per point and colour.
  ## C0 = (1/V) sum_p lambda_p^2 exp(-2 t lambda_p), lambda_p = sum_mu lambda_mu (the free value of
  ## <|Delta chi|^2>, or <|D^2 psi|^2>): sum_mu e_mu prod_{nu != mu} a_nu + sum_{mu != nu} c_mu c_nu prod_{rho != mu,nu} a_rho,
  ## with e_mu = (1/L_mu) sum_n lambda_n^2 exp(-2 t lambda_n).
  let nd = geom.len
  var a, c, e = newSeq[float](nd)
  for mu in 0..<nd:
    let L = geom[mu]
    for n in 0..<L:
      let p2 = if dirac:
                 diracLambda((2.0*PI*n.float + (if periodic[mu]: 0.0 else: PI))/L.float, hisq)
               else:
                 let s = sin(PI*n.float/L.float)
                 4.0*s*s
      let w = exp(-2.0*t*p2)
      a[mu] += w
      c[mu] += p2*w
      e[mu] += p2*p2*w
    a[mu] /= L.float
    c[mu] /= L.float
    e[mu] /= L.float
  result.a = 1.0
  for mu in 0..<nd: result.a *= a[mu]
  result.b = newSeq[float](nd)
  for mu in 0..<nd:
    var r = 0.5*c[mu]
    for nu in 0..<nd:
      if nu != mu: r *= a[nu]
    result.b[mu] = r
  for mu in 0..<nd:
    var r = e[mu]
    for nu in 0..<nd:
      if nu != mu: r *= a[nu]
    result.c += r
    for nu in 0..<nd:
      if nu == mu: continue
      var q = c[mu]*c[nu]
      for rho in 0..<nd:
        if rho != mu and rho != nu: q *= a[rho]
      result.c += q

proc sci(x: float): string = x.formatFloat(ffScientific, 15)

#[ Chebyshev moments of the static probe ]#

proc besselIeScaled(z: float; mmax: int): seq[float] =
  ## e^-z I_m(z) for m = 0..mmax (modified Bessel functions), by Miller's backward recurrence
  ## I_{m-1} = I_{m+1} + (2m/z) I_m normalized with e^-z [I_0(z) + 2 sum_{m>0} I_m(z)] = 1.
  result = newSeq[float](mmax + 1)
  if z <= 0.0:
    result[0] = 1.0
    return
  let n = mmax + 20 + int(sqrt(80.0*max(z, 1.0)))
  var r = newSeq[float](n + 2)
  r[n] = 1.0
  for m in countdown(n, 1):
    r[m-1] = r[m+1] + (2.0*m.float/z)*r[m]
    if r[m-1] > 1e200:
      for j in (m-1)..n: r[j] *= 1e-200
  var sum = r[0]
  for m in 1..n: sum += 2.0*r[m]
  for m in 0..mmax: result[m] = r[m]/sum

proc chebOrder(t, b, afloor, tol: float): int =
  ## Highest Chebyshev order needed at flow time t: the smallest n whose series tail
  ## 2 sum_{m>n} e^-z I_m(z), z = b t, is at most tol afloor / max(1, z^2). The coefficients
  ## bound the moments' weights (|mu_m| <= 1), afloor (the free A at t) sets the scale of A, and
  ## 1/z^2 covers B and C, which carry one and two more powers of u <= b against A ~ 1/t^2.
  let z = b*t
  let mcap = 60 + int(sqrt(2.0*max(z, 1.0)*760.0))
  let ie = besselIeScaled(z, mcap)
  let thr = tol*afloor/max(1.0, z*z)
  var tail = 0.0
  var m = mcap
  while m > 0:
    let nt = tail + 2.0*ie[m]
    if nt > thr: return max(m, 4)
    tail = nt
    dec m
  4

proc chebEvaluate(mu: seq[float]; nmom: int; b: float; ie: seq[float]): tuple[a, b, c: float] =
  ## A = <e^{-2tu}>, B = (1/2) <u e^{-2tu}>, C = <u^2 e^{-2tu}> from the moments mu_m = <T_m(y)>,
  ## y = 2u/b - 1, where e^{-2tu} = sum_m (2 - delta_m0) (-1)^m e^-z I_m(z) T_m(y), z = t b, and
  ## u T_m = (b/2) (T_m + (T_{m+1} + T_{|m-1|})/2). Uses mu[0..nmom+2] and ie[0..nmom].
  var nu = newSeq[float](nmom + 2)
  for m in 0..nmom+1: nu[m] = 0.5*b*(mu[m] + 0.5*(mu[m+1] + mu[abs(m-1)]))
  var a, bb, c = 0.0
  for m in 0..nmom:
    let rho = 0.5*b*(nu[m] + 0.5*(nu[m+1] + nu[abs(m-1)]))
    let cm = (if m == 0: 1.0 else: 2.0)*(if (m and 1) == 1: -1.0 else: 1.0)*ie[m]
    a += cm*mu[m]
    bb += cm*nu[m]
    c += cm*rho
  (a, 0.5*bb, c)

proc flowGrid(stepSizes, maxFlowTimes: seq[float]): seq[float] =
  ## The flow times of the step schedule, with the RK3 loop's arithmetic (t += eps).
  var t = 0.0
  result = @[0.0]
  for i in 0..<stepSizes.len:
    let eps = stepSizes[i]
    let steps = round((maxFlowTimes[i] - t)/eps).int
    for s in 0..<steps:
      t += eps
      result.add t

proc newStag3V[G,T](g, g3: openArray[G]; v: T): auto =
  ## QEX's newStag3 (one-link hops in g, three-link hops in g3; physics/stagD) with the vector
  ## type of v, as newStag(g, v) for one-link hops.
  var l = g[0].l
  template t: untyped = evalType(v[0])
  var r: Staggered[G,t]
  r.se = initStagD3T(l, t, "even")
  r.so = initStagD3T(l, t, "odd")
  r.g = newSeq[G](0)
  for i in 0..<g.len:
    r.g.add g[i]
    r.g.add g3[i]
  r

#[ flow ]#

proc runProbeFlow[G,V](u0: seq[G]; eta: seq[V]; etaNorm: seq[float]; groupOf, indexInGroup: seq[int];
                       tmaxOf: seq[float]; groupInfo: seq[string]; kind: FlowKind; c1: float;
                       meas: seq[MeasurementKind]; stepSizes, maxFlowTimes: seq[float]; withFree: bool;
                       nhypAlpha: seq[float]; periodic: seq[bool]; diracOp: DiracOperator;
                       action: DiracAction; useGpu: bool; cheb: ChebSettings; gaugeLog, probeLog: File) =
  ## Flow the gauge field and the probes together. In each Runge--Kutta stage
  ## the probe uses the links of that stage (Luescher's scheme), before the
  ## links are advanced; the gauge update is alphasflow's.
  let lo = u0[0].l
  let nd = lo.nDim
  let nc = u0[0][0].nrows.float
  let geom = lo.physGeom
  let ns = eta.len
  let cf = (nc*nc - 1.0)/(2.0*nc)
  let g2norm = 8.0*PI*PI/(3.0*cf)
  let gc = case kind
    of WilsonFlow, StaticLinks, DiracLinks: GaugeActionCoeffs(plaq: 1.0)
    of SymanzikFlow: Symanzik(1.0)
    of RectangleFlow: gaugeActRect(1.0, c1)
  let label = if kind == RectangleFlow: $kind & "(c1=" & $c1 & ")" else: $kind
  let dirac = kind == DiracLinks
  let staticLinks = kind in {StaticLinks, DiracLinks}
  let hisq = action == HisqAction
  let gpuOn = dirac and useGpu
  if dirac and withFree: qexError "free-probe is not available for Dirac flows"
  if hisq and not dirac: qexError "\"action\": \"hisq\" is available for Dirac flows only"
  if hisq and nhypAlpha.len > 0: qexError "HISQ brings its own smearing: drop \"smearing\""
  let chebOn = cheb.meth == ChebyshevMethod
  if chebOn and not dirac: qexError "\"method\": \"chebyshev\" is available for Dirac flows only"
  when probePrecision == "S":
    if chebOn: qexError "the Chebyshev moments need probe precision D (single precision loses the cancellations at large t)"
  if gpuOn and diracOp != DslashSquared:
    qexError "the GPU Dirac flow implements \"dslash-squared\"; run \"sum-dmu-squared\" with --device=cpu"

  var u = u0.newOneOf()
  var p = u0.newOneOf()
  var f = u0.newOneOf()
  threads:
    for mu in 0..<nd: u[mu] := u0[mu]
  var smearedPlaquette = NaN
  if nhypAlpha.len > 0:
    if not staticLinks: qexError "nHYP smearing is available for static and Dirac flows only"
    let coef = HypCoefs(alpha1: nhypAlpha[0], alpha2: nhypAlpha[1], alpha3: nhypAlpha[2])
    coef.smear(u0, u)
    let plq = u.plaq
    let nl = plq.len div 2
    smearedPlaquette = plq[0..<nl].sum + plq[nl..^1].sum
  if dirac:
    # fermion boundary conditions and staggered phases on the (smeared) links, as in the HMC
    threads:
      u.setBC(periodic)
      threadBarrier()
      u.stagPhase()

  let nf = if withFree: ns else: 0
  var chi, dchi = newSeq[V](ns)
  var chif, dchif = newSeq[V](nf)
  for k in 0..<ns:
    chi[k] = eta[k].newOneOf()
    dchi[k] = eta[k].newOneOf()
    threads: chi[k] := eta[k]
  for k in 0..<nf:
    chif[k] = eta[k].newOneOf()
    dchif[k] = eta[k].newOneOf()
    threads: chif[k] := eta[k]
  var lapv = eta[0].newOneOf()
  # The probe moves in its own copy of the links when its precision differs from the gauge field's.
  when gaugePrecision == probePrecision:
    template ul: untyped = u
    template syncLinks() = discard
  else:
    var ul = newGaugeP(lo, probePrecision)
    template syncLinks() =
      threads:
        for mu in 0..<nd: ul[mu] := u[mu]
  var pf = ul.newTransporters(chi[0], 1)
  var pb = ul.newTransporters(chi[0], -1)
  var hf = newShifters(chi[0], 1)
  var hb = newShifters(chi[0], -1)
  # Dirac flows: the staggered operator in the phased links (it shares the link fields) and
  # work vectors; built only for them, since its even/odd shifts constrain the layout. HISQ: fat
  # and Naik links smeared from the phased links (MILC applies the phases before smearing too),
  # one staggered operator with one- and three-link hops, and its restriction to each direction.
  var stag: typeof(newStag(ul, chi[0]))
  var stagDir: seq[typeof(stag)]
  var hfl, hll: typeof(u)
  var wv, ws, wt: V
  if hisq:
    hfl = u.newOneOf()
    hll = u.newOneOf()
    var coef: HisqCoefs
    coef.init()
    coef.smear(u, hfl, hll)
  when gaugePrecision == probePrecision:
    template hflp: untyped = hfl
    template hllp: untyped = hll
  else:
    var hflp, hllp: typeof(ul)
    if hisq:
      hflp = newGaugeP(lo, probePrecision)
      hllp = newGaugeP(lo, probePrecision)
      threads:
        for mu in 0..<nd:
          hflp[mu] := hfl[mu]
          hllp[mu] := hll[mu]
  if dirac:
    syncLinks()
    if hisq:
      stag = newStag3V(hflp, hllp, chi[0])
      for mu in 0..<nd: stagDir.add stag.subdirs(@[2*mu, 2*mu+1])
    else:
      stag = newStag(ul, chi[0])
    wv = eta[0].newOneOf()
    ws = eta[0].newOneOf()
    wt = eta[0].newOneOf()
  var t = 0.0

  when gpuBackend != "":
    var op: DevDirac
    if gpuOn:
      op = newDevDirac(devComm, lo, hisq, ns, gpuIpc, gpuAwareMpi)
      if hisq: op.uploadLinks(hflp, hllp)
      else: op.uploadLinks(ul, newSeq[typeof(ul[0])]())
      for k in 0..<ns: op.uploadSource(k, eta[k])
      for line in op.describeAll(): echo "GPU ", label, " ", line
      echo "GPU ", label, " device memory on rank 0: ", (devBytes.float/1073741824.0).formatFloat(ffDecimal, 3),
        " GiB, ", batch, " sources per kernel, ", gpuBackend
  else:
    if gpuOn: qexError "this probeflow was built without GPU support (-d:gpu=hip|cuda)"

  template hop(r, mu, x: untyped) =
    ## r = D_mu x inside a threads block: (1/2) [U_mu(.) x(.+mu) - U_mu(.-mu)^dag x(.-mu)] in the
    ## phased links that pf, pb carry (the staggered phase eta_mu is in the links), or for HISQ
    ## QEX's stagD restricted to the one- and three-link hops in direction mu.
    if hisq:
      threadBarrier()  # stagD splits the sites over threads unlike whole-field loops still reading r
      stagDir[mu].D(r, x, 0.0)
      threadBarrier()
    else:
      r := 0.5*(pf[mu]^*x)
      r -= 0.5*(pb[mu]^*x)

  template applyDirac(r, x: untyped) =
    ## r = P x inside a threads block, P = (sum_mu D_mu)^2 (QEX stagD twice) or sum_mu D_mu^2.
    ## Uses wv and ws (HISQ sum_mu D_mu^2: also wt); x and r must be none of them.
    if diracOp == DslashSquared:
      stag.D(wv, x, 0.0)
      threadBarrier()
      stag.D(r, wv, 0.0)
      threadBarrier()
    elif hisq:
      r := 0
      for mu in 0..<nd:
        hop(ws, mu, x)
        hop(wt, mu, ws)
        r += wt
    else:
      r := 0
      for mu in 0..<nd:
        hop(ws, mu, x)
        r += 0.5*(pf[mu]^*ws)
        r -= 0.5*(pb[mu]^*ws)

  template gaugeGradient() =
    ## alphasflow's force (QEX gaugeForce, 1/Nc normalization).
    gc.gaugeForce(u, f)

  template gaugeAdvance(a, b: float; save: bool) =
    ## v = a*p + b*f, V <- exp(v) V; keep v in p when the next stage needs it.
    threads:
      for e in u[0]:
        for mu in 0..<nd:
          var v = load1(f[mu][e])
          v := b*f[mu][e]
          if a != 0.0: v += a*p[mu][e]
          let w = exp(v)*u[mu][e]
          if save: p[mu][e] := v
          u[mu][e] := w

  template probeStage(c, a, eps: float) =
    ## d = c*eps*Delta chi + a*d, chi += d, for the probe in the current links
    ## and for the free probe; a = 0 starts a step.
    when gpuBackend != "":
      if gpuOn:
        var active: seq[int]
        for k in 0..<ns:
          if t + eps <= tmaxOf[k] + 1e-9: active.add k
        op.stage(active, c, a, eps)
    if not gpuOn:
      syncLinks()
      pf.setLinks(ul)
      pb.setLinks(ul)
    let ce = c*eps
    for k in 0..<ns:
      if gpuOn: break
      if t + eps > tmaxOf[k] + 1e-9: continue
      if dirac:
        threads:
          applyDirac(lapv, chi[k])
          if a == 0.0: dchi[k] := ce*lapv
          else: dchi[k] := ce*lapv + a*dchi[k]
          chi[k] += dchi[k]
        continue
      threads:
        lapv := (-2.0*nd.float)*chi[k]
        for mu in 0..<nd:
          lapv += pf[mu]^*chi[k]
          lapv += pb[mu]^*chi[k]
        if a == 0.0: dchi[k] := ce*lapv
        else: dchi[k] := ce*lapv + a*dchi[k]
        chi[k] += dchi[k]
    for k in 0..<nf:
      if t + eps > tmaxOf[k] + 1e-9: continue
      threads:
        lapv := (-2.0*nd.float)*chif[k]
        for mu in 0..<nd:
          lapv += hf[mu]^*chif[k]
          lapv += hb[mu]^*chif[k]
        if a == 0.0: dchif[k] := ce*lapv
        else: dchif[k] := ce*lapv + a*dchif[k]
        chif[k] += dchif[k]

  when gpuBackend != "":
    template gpuCheck() =
      ## The GPU's D psi of source 0 against QEX's stagD in the same links.
      var dd, dn: float
      op.dslashOf(0, wv)
      threads:
        stag.D(ws, chi[0], 0.0)
        threadBarrier()
        wt := wv - ws
        let d0 = wt.norm2
        let d1 = ws.norm2
        threadMaster:
          dd = d0
          dn = d1
      echo "CHECK ", label, " |D psi (GPU) - D psi (QEX stagD)|^2 / |D psi|^2 = ", sci(dd/dn)

  template timeLines(asum, bsum, csum, afsum, bfsum: seq[float]; count: seq[int]) =
    ## The EXACT line and each group's DP (DPCV) and SPREAD lines at flow time t, from the sums
    ## over the group's sources.
    block:
      let ts = t.formatFloat(ffDecimal, 3)
      let ng = groupInfo.len
      let (a0, b0mu, c0) = freeProbe(geom, t, dirac, periodic, hisq)
      var b0s, b0t = 0.0
      for mu in 0..<nd:
        if mu < nd-1: b0s += b0mu[mu]
        else: b0t += b0mu[mu]
      let b0 = b0s + b0t
      let d0 = 8.0*t*b0/a0
      let s0 = 8.0*t*t*(c0/a0 - 4.0*b0*b0/(a0*a0))
      if staticLinks:
        probeLog.write "EXACT " & ts & " " & [a0, b0s, b0t, d0, c0, s0].map(sci).join(" ") & "\n"
      else:
        probeLog.write "EXACT " & ts & " " & [a0, b0s, b0t, d0].map(sci).join(" ") & "\n"
      for g in 0..<ng:
        if count[g] == 0: continue
        let am = asum[g]/count[g].float
        let bm = bsum[g]/count[g].float
        let dp = 8.0*t*bm/am
        let g2 = if dirac: 4.0/dp - 1.0 else: g2norm*(dp - d0)
        probeLog.write "DP " & ts & " " & $g & " " & [dp, g2].map(sci).join(" ") & "\n"
        if staticLinks:
          let cm = csum[g]/count[g].float
          let spread = 8.0*t*t*(cm/am - 4.0*bm*bm/(am*am))
          probeLog.write "SPREAD " & ts & " " & $g & " " & [spread, s0].map(sci).join(" ") & "\n"
          echo "SPREAD ", label, " ", ts, " group ", g, " D ", spread.formatFloat(ffDecimal, 12), " D0 ", s0.formatFloat(ffDecimal, 12)
        if withFree:
          let afm = afsum[g]/count[g].float
          let bfm = bfsum[g]/count[g].float
          let dpcv = 8.0*t*(bm - bfm + b0)/(am - afm + a0)
          probeLog.write "DPCV " & ts & " " & $g & " " & [dpcv, g2norm*(dpcv - d0)].map(sci).join(" ") & "\n"
        if dirac:
          echo "PROBE ", label, " ", ts, " group ", g, " d_psi ", dp.formatFloat(ffDecimal, 12), " 4/d_psi-1 ", g2.formatFloat(ffDecimal, 12)
        else:
          echo "PROBE ", label, " ", ts, " group ", g, " dP ", dp.formatFloat(ffDecimal, 12), " g2P ", g2.formatFloat(ffDecimal, 12)

  template measure() =
    if not staticLinks or t == 0.0:
      let gline = (if staticLinks: u0 else: u).gaugeLine(meas, t)
      gaugeLog.write gline
      echo gline.replace("FLOW", label).strip
    if not gpuOn:
      syncLinks()
      pf.setLinks(ul)
      pb.setLinks(ul)
    var gpuValues = newSeq[array[4, float]](ns)   # GPU: |psi|^2, Re<D psi, D_s psi>, Re<D psi, D_t psi>, |D^2 psi|^2
    when gpuBackend != "":
      if gpuOn:
        if t == 0.0: gpuCheck()
        var active: seq[int]
        for k in 0..<ns:
          if t <= tmaxOf[k] + 1e-9: active.add k
        let m = op.measure(active)
        for j, k in active: gpuValues[k] = m[j]
    let ts = t.formatFloat(ffDecimal, 3)
    let ng = groupInfo.len
    var asum, afsum, bsum, bfsum, csum = newSeq[float](ng)
    var count = newSeq[int](ng)
    template kinetic(x: untyped; sf: untyped; norm: float): tuple[a, bs, bt: float] =
      ## A and the spatial/temporal parts of B for one probe, per point and colour:
      ## B_mu = (1/2) sum_x |V_mu chi(x+mu) - chi(x)|^2 = |chi|^2 - Re<chi, V_mu chi(.+mu)>.
      var n: float
      var r: array[8, float]
      threads:
        let a0 = x.norm2
        threadMaster: n = a0
        for mu in 0..<nd:
          let r0 = redot(x, sf[mu]^*x)
          threadMaster: r[mu] = r0
      var bs, bt = 0.0
      for mu in 0..<nd:
        if mu < nd-1: bs += (n - r[mu])/norm
        else: bt += (n - r[mu])/norm
      (n/norm, bs, bt)
    template secondMoment(x: untyped; sf, sb: untyped; norm: float): float =
      ## C = <|Delta chi|^2> per point and colour.
      var n: float
      threads:
        lapv := (-2.0*nd.float)*x
        for mu in 0..<nd:
          lapv += sf[mu]^*x
          lapv += sb[mu]^*x
        let c0 = lapv.norm2
        threadMaster: n = c0
      n/norm
    template diracMoments(x: untyped; norm: float; check: bool): tuple[a, bs, bt, c: float] =
      ## Dirac probe, per point and colour: A = |x|^2, B_mu and C = |P x|^2, with
      ##   (sum_mu D_mu)^2: B_mu = (1/2) Re<D x, D_mu x>,  sum_mu D_mu^2: B_mu = (1/2) |D_mu x|^2,
      ## so that B = sum_mu B_mu = -(1/2) Re<x, P x> = -(1/4) dA/dt either way. With check, the
      ## relative difference between QEX's stagD and sum_mu D_mu from the transporters is printed.
      var n, c, dd, dn: float
      var r: array[8, float]
      threads:
        let a0 = x.norm2
        threadMaster: n = a0
        if diracOp == DslashSquared:
          stag.D(wv, x, 0.0)
          threadBarrier()
          if check: wt := 0
          for mu in 0..<nd:
            hop(ws, mu, x)
            let r0 = redot(wv, ws)
            threadMaster: r[mu] = r0
            if check: wt += ws
          if check:
            wt -= wv
            let d0 = wt.norm2
            let d1 = wv.norm2
            threadMaster:
              dd = d0
              dn = d1
          stag.D(lapv, wv, 0.0)
          threadBarrier()
        else:
          lapv := 0
          for mu in 0..<nd:
            hop(ws, mu, x)
            let r0 = ws.norm2
            threadMaster: r[mu] = r0
            if hisq:
              hop(wt, mu, ws)
              lapv += wt
            else:
              lapv += 0.5*(pf[mu]^*ws)
              lapv -= 0.5*(pb[mu]^*ws)
        let c0 = lapv.norm2
        threadMaster: c = c0
      if check:
        echo "CHECK ", label, " |D psi (stagD) - sum_mu D_mu psi (", (if hisq: "stagD per direction" else: "transporters"),
          ")|^2 / |D psi|^2 = ", sci(dd/dn)
      var bs, bt = 0.0
      for mu in 0..<nd:
        if mu < nd-1: bs += 0.5*r[mu]/norm
        else: bt += 0.5*r[mu]/norm
      (n/norm, bs, bt, c/norm)
    for k in 0..<ns:
      if t > tmaxOf[k] + 1e-9: continue
      let g = groupOf[k]
      var a, bs, bt, c: float
      if gpuOn:
        let m = gpuValues[k]
        (a, bs, bt, c) = (m[0]/etaNorm[k], 0.5*m[1]/etaNorm[k], 0.5*m[2]/etaNorm[k], m[3]/etaNorm[k])
      elif dirac:
        (a, bs, bt, c) = diracMoments(chi[k], etaNorm[k], diracOp == DslashSquared and k == 0 and t == 0.0)
      else:
        (a, bs, bt) = kinetic(chi[k], pf, etaNorm[k])
        if staticLinks: c = secondMoment(chi[k], pf, pb, etaNorm[k])
      asum[g] += a
      bsum[g] += bs + bt
      inc count[g]
      var values = @[a, bs, bt]
      if staticLinks:
        csum[g] += c
        values.add c
      if withFree:
        let (af, bfs, bft) = kinetic(chif[k], hf, etaNorm[k])
        afsum[g] += af
        bfsum[g] += bfs + bft
        values.add @[af, bfs, bft]
        if staticLinks: values.add secondMoment(chif[k], hf, hb, etaNorm[k])
      probeLog.write "PROBE " & ts & " " & $g & " " & $indexInGroup[k] & " " & values.map(sci).join(" ") & "\n"
    timeLines(asum, bsum, csum, afsum, bfsum, count)

  if dirac and hisq:
    let opName = if diracOp == DslashSquared: "D^2 = (sum_mu D_mu)^2 (QEX stagD)" else: "sum_mu D_mu^2"
    var bcs = ""
    for mu in 0..<nd: bcs.add(if periodic[mu]: 'p' else: 'a')
    probeLog.write "# Staggered Dirac probe d psi/dt = P psi, P = " & opName & ", massless, HISQ operator: " &
      "fat links F (fat7, U(3) projection, asqtad with Lepage term) and Naik links N (QEX physics/hisqLinks, " &
      "MILC coefficients, Naik epsilon 0), smeared from the unflowed links (no gauge flow) after the " &
      "staggered phases and fermion boundary conditions " & bcs & " were put on them\n"
  elif dirac:
    let opName = if diracOp == DslashSquared: "D^2 = (sum_mu D_mu)^2 (QEX stagD)" else: "sum_mu D_mu^2"
    var bcs = ""
    for mu in 0..<nd: bcs.add(if periodic[mu]: 'p' else: 'a')
    probeLog.write "# Staggered Dirac probe d psi/dt = P psi, P = " & opName & ", massless, in the " &
      (if nhypAlpha.len > 0: "nHYP-smeared (alpha = " & $nhypAlpha & ", smeared plaquette " &
         smearedPlaquette.formatFloat(ffDecimal, 15) & ") " else: "") &
      "unflowed links (no gauge flow), staggered phases, fermion boundary conditions " & bcs & "\n"
  elif staticLinks and nhypAlpha.len > 0:
    probeLog.write "# Noise probe in the nHYP-smeared unflowed links (no gauge flow), alpha = " & $nhypAlpha &
      ", smeared plaquette " & smearedPlaquette.formatFloat(ffDecimal, 15) & "\n"
  elif staticLinks:
    probeLog.write "# Noise probe in the unflowed links (no gauge flow)\n"
  else:
    probeLog.write "# Noise probe, flow " & label & ", plaquette coefficient " & $gc.plaq &
      ", rectangle coefficient " & $gc.rect & "\n"
  for g, info in groupInfo:
    probeLog.write "# group " & $g & ": " & info & "\n"
  probeLog.write "# Per point and colour; flow time t in lattice units; Nc = " & $nc.int & ", C_F = " & $cf & "\n"
  probeLog.write "# precision: gauge " & gaugePrecision & ", probe " & probePrecision & "\n"
  when gpuBackend != "":
    if gpuOn:
      probeLog.write "# probe evolved on GPUs (" & gpuBackend & "): " & $devComm.size & " ranks, rank geometry " &
        $op.rankGeom & ", local block " & $op.geom.L & ", " & $batch & " sources per kernel\n"
  let cCol = if staticLinks: " C" else: ""
  let cfCol = if staticLinks: " C_free" else: ""
  if withFree:
    probeLog.write "# PROBE t group source A B_spatial B_temporal" & cCol & " A_free B_free_spatial B_free_temporal" & cfCol & "\n"
  elif chebOn:
    probeLog.write "# PROBE t group source A B C\n"
  else:
    probeLog.write "# PROBE t group source A B_spatial B_temporal" & cCol & "\n"
  if dirac:
    if hisq:
      probeLog.write "#   A = <|psi_t|^2>, B = -(1/2) Re<psi_t, P psi_t> = -(1/4) dA/dt = sum_mu B_mu, with D_mu psi = (1/2) [F_mu psi(x+mu) - F_mu(x-mu)^dag psi(x-mu) + N_mu psi(x+3mu) - N_mu(x-3mu)^dag psi(x-3mu)]\n"
    else:
      probeLog.write "#   A = <|psi_t|^2>, B = -(1/2) Re<psi_t, P psi_t> = -(1/4) dA/dt = sum_mu B_mu, with D_mu psi = (1/2) [U_mu psi(x+mu) - U_mu(x-mu)^dag psi(x-mu)]\n"
    if chebOn:
      probeLog.write "#   (the Chebyshev moments give B, not its split over directions, which needs psi_t itself)\n"
    elif diracOp == DslashSquared:
      probeLog.write "#   and B_mu = (1/2) Re<D psi_t, D_mu psi_t>; B_spatial sums mu < nd-1\n"
    else:
      probeLog.write "#   and B_mu = (1/2) <|D_mu psi_t|^2>; B_spatial sums mu < nd-1\n"
    probeLog.write "#   C = <|P psi_t|^2> = -dB/dt\n"
    if chebOn:
      probeLog.write "# Chebyshev moments instead of flow steps: with the links fixed, psi_t = exp(t P) eta, so per source\n" &
        "#   A = <eta, exp(2tP) eta>, B = (1/2) <eta, u exp(2tP) eta>, C = <eta, u^2 exp(2tP) eta>   (u = -P, per |eta|^2),\n" &
        "# all from mu_m = <eta, T_m(Y) eta>/|eta|^2 with Y = 2u/b - 1 and b >= the largest eigenvalue of u:\n" &
        "#   exp(-2tu) = sum_m (2 - delta_m0) (-1)^m e^-z I_m(z) T_m(Y), z = t b,  u T_m = (b/2) (T_m + (T_{m+1} + T_{|m-1|})/2).\n" &
        "# The recurrence v_{k+1} = 2 Y v_k - v_{k-1} (v_0 = eta) gives two moments per application of P:\n" &
        "#   mu_2k = 2 |v_k|^2 - mu_0, mu_2k+1 = 2 Re<v_k+1, v_k> - mu_1. No step error: the flow times listed are\n" &
        "# output times only (from step-sizes and step-size-transition-flow-times), and any other t follows from\n" &
        "# the MOMENTS lines. |v_k|^2 <= |eta|^2 holds when b bounds the spectrum and is checked.\n"
    let freeEig = if hisq: "sum_mu (9/8 sin p_mu - 1/24 sin 3 p_mu)^2" else: "sum_mu sin^2 p_mu"
    probeLog.write "# EXACT t A0 B0_spatial B0_temporal dP0 C0 D0   (exact free values on this lattice, continuous flow time: -P has eigenvalues " & freeEig & ", p_mu = (2 pi n + pi [antiperiodic])/L_mu; dP0 = 8 t B0/A0, D0 = 8 t^2 (C0/A0 - 4 B0^2/A0^2))\n"
    probeLog.write "# DP t group d_psi 4/d_psi-1   (source averages over the group: d_psi = 8 t B/A)\n"
  else:
    probeLog.write "#   A = <|chi_t|^2>, B = (1/2) sum_mu <|V_mu chi_t(x+mu) - chi_t(x)|^2>; B_spatial sums mu < nd-1\n"
    if withFree:
      probeLog.write "#   A_free, B_free: the same noise evolved with unit links\n"
    if staticLinks:
      probeLog.write "#   C = <|Delta chi_t|^2> = -dB/dt\n"
      probeLog.write "# EXACT t A0 B0_spatial B0_temporal dP0 C0 D0   (exact free values on this lattice, continuous flow time; dP0 = 8 t B0/A0, D0 = 8 t^2 (C0/A0 - 4 B0^2/A0^2))\n"
    else:
      probeLog.write "# EXACT t A0 B0_spatial B0_temporal dP0   (exact free values on this lattice, continuous flow time; dP0 = 8 t B0/A0)\n"
    probeLog.write "# DP t group dP g2P   (source averages over the group: dP = 8 t B/A, g2P = 8 pi^2/(3 C_F) (dP - dP0))\n"
  if withFree:
    probeLog.write "# DPCV t group dPcv g2Pcv   (dPcv = 8 t (B - B_free + B0)/(A - A_free + A0), g2Pcv = 8 pi^2/(3 C_F) (dPcv - dP0))\n"
  if staticLinks:
    probeLog.write "# SPREAD t group D D0   (source averages over the group: D = 8 t^2 (C/A - 4 B^2/A^2))\n"
  probeLog.write "# For ensemble results form 8 t <B>/<A> from the PROBE columns and subtract dP0.\n"

  let start = epochTime()
  var nsteps = 0
  if chebOn:
    let grid = flowGrid(stepSizes, maxFlowTimes)
    let tEnd = grid[^1]
    when gpuBackend != "":
      if gpuOn: gpuCheck()
    template chebSteps(srcs: seq[int]; s, a1, a2: float): seq[array[2, float]] =
      ## d = s P x + a1 x + a2 d for the probe vectors x and their second vectors d, then x <-> d;
      ## per source |d|^2 and Re<d, x> (before the exchange), summed over the lattice.
      block:
        var res: seq[array[2, float]]
        when gpuBackend != "":
          if gpuOn:
            res = op.chebStep(srcs, s, a1, a2)
            op.swapVectors()
        if not gpuOn:
          for i in 0..<srcs.len:
            let k = srcs[i]
            var n2, rx: float
            threads:
              applyDirac(lapv, chi[k])
              dchi[k] := a2*dchi[k] + s*lapv
              dchi[k] += a1*chi[k]
              let n0 = dchi[k].norm2
              let r0 = redot(dchi[k], chi[k])
              threadMaster:
                n2 = n0
                rx = r0
            swap(chi[k], dchi[k])
            res.add [n2, rx]
        res
    template resetSources(srcs: seq[int]) =
      ## x = eta, d = 0.
      when gpuBackend != "":
        if gpuOn:
          for k in srcs: op.uploadSource(k, eta[k])
      if not gpuOn:
        for i in 0..<srcs.len:
          let k = srcs[i]
          threads:
            chi[k] := eta[k]
            dchi[k] := 0
    var all: seq[int]
    for k in 0..<ns: all.add k
    resetSources(all)
    # the spectral bound b: given, or (1 + margin) times a power-iteration estimate of the largest
    # eigenvalue of u = -P from source 0, |P x|^2/<x, -P x> (a lower bound that rises to it)
    var chebB, chebPower = 0.0
    var powerIters = 0
    if cheb.bound > 0.0:
      chebB = cheb.bound
    else:
      # an even count, so that the GPU's exchanges of x and d (all sources at once) cancel
      powerIters = 2*((max(cheb.powerIterations, 2) + 1) div 2)
      var n = sqrt(etaNorm[0])
      for it in 0..<powerIters:
        let r = chebSteps(@[0], -1.0/n, 0.0, 0.0)
        chebPower = r[0][0]*n/r[0][1]
        n = sqrt(r[0][0])
      chebB = chebPower*(1.0 + cheb.margin)
      resetSources(@[0])
    var moments = newSeq[seq[float]](ns)
    var nmomOf, itersOf = newSeq[int](ns)
    var chebIters, restarts = 0
    var normMax = 0.0
    while true:
      for k in 0..<ns:
        let tk = min(tmaxOf[k], tEnd)
        nmomOf[k] = chebOrder(tk, chebB, freeProbe(geom, tk, dirac, periodic, hisq).a, cheb.tolerance)
        itersOf[k] = (nmomOf[k] + 3) div 2
        moments[k] = newSeq[float](2*itersOf[k] + 1)
        moments[k][0] = 1.0
      var ok = true
      normMax = 1.0
      for it in 1..max(itersOf):
        var active: seq[int]
        for k in 0..<ns:
          if it <= itersOf[k]: active.add k
        let r = if it == 1: chebSteps(active, -2.0/chebB, -1.0, 0.0)
                else: chebSteps(active, -4.0/chebB, -2.0, -1.0)
        inc chebIters
        for j, k in active:
          let nn = r[j][0]/etaNorm[k]
          let rr = r[j][1]/etaNorm[k]
          normMax = max(normMax, nn)
          if it == 1:
            moments[k][1] = rr
          else:
            moments[k][2*it - 1] = 2.0*rr - moments[k][1]
          moments[k][2*it] = 2.0*nn - 1.0
        if normMax > 1.0 + 1e-6:
          ok = false
          break
      if ok: break
      inc restarts
      if restarts > 4:
        qexError "Chebyshev moments: |v_k|^2/|eta|^2 = " & $normMax & " > 1 after " & $restarts &
          " larger bounds (b = " & $chebB & "): give \"chebyshev-bound\""
      echo "CHEBYSHEV ", label, " |v_k|^2/|eta|^2 = ", sci(normMax), " > 1 with b = ", sci(chebB), ": b x 1.25, restart"
      chebB *= 1.25
      resetSources(all)
    let maxNmom = max(nmomOf)
    let how = if cheb.bound > 0.0: "given"
              else: "(1 + " & $cheb.margin & ") x " & sci(chebPower) & " from " & $powerIters & " power iterations" &
                    (if restarts > 0: ", x 1.25^" & $restarts & " after restarts" else: "")
    probeLog.write "# CHEBYSHEV b " & sci(chebB) & " (" & how & "); " & $chebIters &
      " steps of the recurrence, highest moment used " & $maxNmom & " (tolerance " & $cheb.tolerance &
      "), max |v_k|^2/|eta|^2 " & sci(normMax) & "\n"
    probeLog.write "# MOMENTS group source b n mu_0 ... mu_n\n"
    for k in 0..<ns:
      probeLog.write "MOMENTS " & $groupOf[k] & " " & $indexInGroup[k] & " " & sci(chebB) & " " &
        $(moments[k].len - 1) & " " & moments[k].map(sci).join(" ") & "\n"
    for tg in grid:
      t = tg
      if t == 0.0:
        let gline = u0.gaugeLine(meas, t)
        gaugeLog.write gline
        echo gline.replace("FLOW", label).strip
      let ts = t.formatFloat(ffDecimal, 3)
      let ie = besselIeScaled(t*chebB, maxNmom)
      var asum, afsum, bsum, bfsum, csum = newSeq[float](groupInfo.len)
      var count = newSeq[int](groupInfo.len)
      for k in 0..<ns:
        if t > tmaxOf[k] + 1e-9: continue
        let g = groupOf[k]
        let (a, bv, c) = chebEvaluate(moments[k], nmomOf[k], chebB, ie)
        asum[g] += a
        bsum[g] += bv
        csum[g] += c
        inc count[g]
        probeLog.write "PROBE " & ts & " " & $g & " " & $indexInGroup[k] & " " & [a, bv, c].map(sci).join(" ") & "\n"
      timeLines(asum, bsum, csum, afsum, bfsum, count)
    echo "CHEBYSHEV ", label, ": b ", sci(chebB), ", ", powerIters, " power iterations, ", chebIters,
      " steps of the recurrence (", restarts, " restarts), highest moment ", maxNmom, ", ",
      (epochTime() - start).formatFloat(ffDecimal, 2), " s"
  else:
    measure()
  for i in 0..<(if chebOn: 0 else: stepSizes.len):
    let eps = stepSizes[i]
    if eps > maxProbeStep:
      qexError "step size " & $eps & " exceeds the probe's RK3 stability bound " & $maxProbeStep
    let epsnc = eps*nc  # compensate QEX's 1/Nc force normalization, as in alphasflow
    let steps = round((maxFlowTimes[i] - t)/eps).int
    for s in 0..<steps:
      if staticLinks:
        # the same low-storage RK3 stages with the links held fixed
        probeStage(1.0/4.0, 0.0, eps)
        probeStage(8.0/9.0, -17.0/9.0, eps)
        probeStage(3.0/4.0, -1.0, eps)
        t += eps
        inc nsteps
        measure()
        continue
      # arXiv:1006.4518, with the matter-field stages of JHEP 04 (2013) 123
      gaugeGradient()
      probeStage(1.0/4.0, 0.0, eps)
      gaugeAdvance(0.0, (-1.0/4.0)*epsnc, true)
      gaugeGradient()
      probeStage(8.0/9.0, -17.0/9.0, eps)
      gaugeAdvance(-17.0/9.0, (-8.0/9.0)*epsnc, true)
      gaugeGradient()
      probeStage(3.0/4.0, -1.0, eps)
      gaugeAdvance(-1.0, (-3.0/4.0)*epsnc, false)
      t += eps
      inc nsteps
      measure()
  when gpuBackend != "":
    if gpuOn:
      if not chebOn:
        echo "GPU ", label, ": ", nsteps, " RK3 steps and their measurements in ",
          (epochTime() - start).formatFloat(ffDecimal, 2), " s"
      op.free()

when isMainModule:
  qexInit()

  let cmd = readCMD()
  if not cmd.hasKey("json"):
    qexError "usage: probeflow --json=FILE [--configuration=N] [--base-filename=ENS] [--output-dir=DIR/]"
  let
    info = parseFile(cmd["json"].getStr())
    cfg = if cmd.hasKey("configuration"): $cmd["configuration"].getInt() else: "0"
    filename = if cmd.hasKey("base-filename"): cmd["base-filename"].getStr() else: ""
    outputDir = if cmd.hasKey("output-dir"): cmd["output-dir"].getStr() else: ""
    latLayout = info["lattice-geometry"].getIntSeq()
    lo = if info.hasKey("rank-geometry"):
           let rnkLayout = info["rank-geometry"].getIntSeq()
           if info.hasKey("simd-geometry"):
             newLayout(latLayout, VLEN, rnkLayout, info["simd-geometry"].getIntSeq())
           else: newLayout(latLayout, rnkLayout)
         else: newLayout(latLayout)
    probeInfo = if info.hasKey("probe"): info["probe"] else: newJObject()
    seed = if probeInfo.hasKey("seed"): probeInfo["seed"].getInt() else: 987654321
    withFree = if probeInfo.hasKey("free-probe"): probeInfo["free-probe"].getBool() else: false
    groupNodes = if probeInfo.hasKey("groups"): probeInfo["groups"].getElems() else: @[probeInfo]
  echo "command line info: ", $cmd
  echo "probe flow info: ", $info
  let useGpu = gpuBackend != "" and not (cmd.hasKey("device") and cmd["device"].getStr() == "cpu")
  if cmd.hasKey("device") and cmd["device"].getStr() notin ["cpu", "gpu"]:
    qexError "--device must be cpu or gpu"
  when gpuBackend != "":
    if useGpu:
      gpuIpc = not (cmd.hasKey("ipc") and cmd["ipc"].getInt() == 0)
      gpuAwareMpi = cmd.hasKey("gpu-aware-mpi") and cmd["gpu-aware-mpi"].getInt() != 0
      let rpn = if cmd.hasKey("ranks-per-node"): cmd["ranks-per-node"].getInt() else: 0
      devComm = newDevComm(rpn)
      echo "GPU backend ", gpuBackend, ": ", devComm.size, " ranks, rank 0 on GPU ", devComm.device, " (",
        gpuName(devComm.device), "), ", devComm.nodeSize, " ranks on its node",
        (if rpn > 0: " (--ranks-per-node=" & $rpn & ")" else: ""), ", IPC ", gpuIpc, ", GPU-aware MPI ", gpuAwareMpi

  var u = newGaugeP(lo, gaugePrecision)
  echo "precision: gauge ", gaugePrecision, ", probe ", probePrecision
  if cmd.hasKey("gauge-file"): u.readGauge(cmd["gauge-file"].getStr())
  elif filename.len > 0: u.readGauge(filename & "_" & cfg & ".lat")
  elif cmd.hasKey("unit-links") and cmd["unit-links"].getInt() != 0:
    echo "no --base-filename, --unit-links=1: flowing unit links (free-field check)"
    threads:
      for mu in 0..<u.len: u[mu] := 1
  else:
    echo "no --base-filename: flowing a random regression field"
    var rg = lo.newRNGField(RngMilc6, 20261202'u64)
    u.random(rg)

  # One set of noise vectors per configuration, shared by all flow kinds.
  type V = typeof(newVectorP(lo, probePrecision))
  let nd = lo.nDim
  let nc = u[0][0].nrows
  var r = lo.newRNGField(RngMilc6, uint64(seed + 1000*parseInt(cfg)))
  var eta: seq[V]
  var etaNorm, tmaxOf: seq[float]
  var groupOf, indexInGroup: seq[int]
  var groupInfo: seq[string]
  for g, node in groupNodes:
    let
      sourceKind = if node.hasKey("source"): node["source"].getStr() else: "z4"
      spacing = if node.hasKey("spacing"): node["spacing"].getInt() else: 1
      sources = if node.hasKey("sources"): node["sources"].getInt() else: 4
      dilute = if node.hasKey("colour-dilution"): node["colour-dilution"].getBool() else: false
      tmax = if node.hasKey("max-flow-time"): node["max-flow-time"].getFloat() else: Inf
    if sourceKind notin ["z4", "sparse"]:
      qexError "probe source must be \"z4\" or \"sparse\""
    if sourceKind == "sparse":
      for L in latLayout:
        if spacing < 1 or L mod spacing != 0:
          qexError "sparse spacing " & $spacing & " must divide every lattice extent " & $latLayout
    if dilute and sources mod nc != 0:
      qexError "with colour dilution the number of sources must be a multiple of " & $nc
    var info = (if sourceKind == "sparse": "Z4 noise on a grid of spacing " & $spacing & " (random offset per source)"
                else: "Z4 noise on every site") & ", " & $sources & " sources"
    if dilute: info &= ", colour diluted"
    if tmax < Inf: info &= ", flow times up to " & $tmax
    groupInfo.add info
    for j in 0..<sources:
      let k = eta.len
      var e = newVectorP(lo, probePrecision)
      threads: e.z4(r)
      let keep = if dilute: j mod nc else: -1
      if sourceKind == "sparse" or dilute:
        # Keep the noise only on the grid x = offset (mod spacing) and, with colour
        # dilution, in one colour; the offset comes from a generator seeded
        # identically on every rank.
        var gen = initRand(seed + 7919*parseInt(cfg) + 104729*k + 1)
        var offset = newSeq[int](nd)
        let step = if sourceKind == "sparse": spacing else: 1
        for mu in 0..<nd: offset[mu] = gen.rand(step-1)
        threads:
          var x = newSeq[cint](nd)
          for i in e.sites:
            lo.coord(x, i)
            var onGrid = true
            for mu in 0..<nd:
              if (x[mu].int - offset[mu] + step) mod step != 0: onGrid = false
            if not onGrid: e{i} := 0
            elif keep >= 0:
              for c in 0..<nc:
                if c != keep: e{i}[c] := 0
      var n: float
      threads:
        let n0 = e.norm2
        threadMaster: n = n0
      eta.add e
      etaNorm.add n
      tmaxOf.add tmax
      groupOf.add g
      indexInGroup.add j

  for flow in info["flows"].pairs:
    let
      kind = flow.key.toFlowKind()
      stepSizes = flow.val["step-sizes"].getFloatSeq()
      maxFlowTimes = flow.val["step-size-transition-flow-times"].getFloatSeq()
    let c1 = if kind == RectangleFlow:
               if not flow.val.hasKey("rectangle-coefficient"):
                 qexError "flow " & flow.key & " needs \"rectangle-coefficient\""
               flow.val["rectangle-coefficient"].getFloat()
             else: 0.0
    var nhypAlpha: seq[float]
    if flow.val.hasKey("smearing"):
      if flow.val["smearing"].getStr() != "nhyp" or not flow.val.hasKey("nhyp-alpha"):
        qexError "flow " & flow.key & ": \"smearing\" must be \"nhyp\", with \"nhyp-alpha\": [a1, a2, a3]"
      nhypAlpha = flow.val["nhyp-alpha"].getFloatSeq()
      if nhypAlpha.len != 3: qexError "flow " & flow.key & ": \"nhyp-alpha\" needs three values"
    var periodic: seq[bool]
    var diracOp = DslashSquared
    var action = StaggeredAction
    if flow.val.hasKey("action"):
      action = case flow.val["action"].getStr()
        of "staggered": StaggeredAction
        of "hisq": HisqAction
        else:
          qexError "flow " & flow.key & ": \"action\" must be \"staggered\" or \"hisq\""
          StaggeredAction
    if kind == DiracLinks:
      if not flow.val.hasKey("bc"):
        qexError "flow " & flow.key & " needs \"bc\": the fermion boundary conditions, e.g. \"pppa\""
      let bc = flow.val["bc"].getStr()
      if bc.len != nd or bc.anyIt(it notin {'p', 'a'}):
        qexError "flow " & flow.key & ": \"bc\" needs " & $nd & " characters p or a, got " & bc
      periodic = bc.mapIt(it == 'p')
      for L in latLayout:
        if L mod 2 != 0: qexError "staggered phases need even lattice extents, got " & $latLayout
      if not flow.val.hasKey("operator"):
        qexError "flow " & flow.key & " needs \"operator\": \"dslash-squared\" ((sum_mu D_mu)^2) or \"sum-dmu-squared\" (sum_mu D_mu^2)"
      diracOp = case flow.val["operator"].getStr()
        of "dslash-squared": DslashSquared
        of "sum-dmu-squared": SumDmuSquared
        else:
          qexError "flow " & flow.key & ": \"operator\" must be \"dslash-squared\" or \"sum-dmu-squared\""
          DslashSquared
    var cheb = ChebSettings(meth: Rk3Method, bound: 0.0, powerIterations: 50, margin: 0.1, tolerance: 1e-12)
    if kind == DiracLinks: cheb.meth = ChebyshevMethod
    if flow.val.hasKey("method"):
      cheb.meth = case flow.val["method"].getStr()
        of "chebyshev": ChebyshevMethod
        of "rk3": Rk3Method
        else:
          qexError "flow " & flow.key & ": \"method\" must be \"chebyshev\" or \"rk3\""
          Rk3Method
    if flow.val.hasKey("chebyshev-bound"): cheb.bound = flow.val["chebyshev-bound"].getFloat()
    if flow.val.hasKey("chebyshev-power-iterations"): cheb.powerIterations = flow.val["chebyshev-power-iterations"].getInt()
    if flow.val.hasKey("chebyshev-margin"): cheb.margin = flow.val["chebyshev-margin"].getFloat()
    if flow.val.hasKey("chebyshev-tolerance"): cheb.tolerance = flow.val["chebyshev-tolerance"].getFloat()
    var meas: seq[MeasurementKind]
    for m in flow.val["measurements"].items: meas.add m.getStr().toMeasurementKind()
    if stepSizes.len != maxFlowTimes.len:
      qexError "number of step sizes must match number of transition flow times"
    var gaugeLog, probeLog: File
    if myRank == 0:
      gaugeLog = open(outputDir & flow.key & "_" & cfg & ".log", fmWrite)
      probeLog = open(outputDir & "probe-" & flow.key & "_" & cfg & ".log", fmWrite)
    else:
      gaugeLog = open("/dev/null", fmWrite)
      probeLog = open("/dev/null", fmWrite)
    runProbeFlow(u, eta, etaNorm, groupOf, indexInGroup, tmaxOf, groupInfo, kind, c1, meas,
                 stepSizes, maxFlowTimes, withFree, nhypAlpha, periodic, diracOp, action, useGpu,
                 cheb, gaugeLog, probeLog)
    gaugeLog.close()
    probeLog.close()

  qexFinalize()
