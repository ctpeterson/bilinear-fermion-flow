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
## reads ENS_N.lat. Without --base-filename it flows a random regression field.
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
import std/[json, strutils, sequtils, math, random, parseopt, os]

const
  maxProbeStep = 0.15  # RK3 stability for the probe needs eps*4*nd < 2.51

type
  FlowKind = enum
    WilsonFlow,
    SymanzikFlow,
    RectangleFlow,
    StaticLinks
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
  else:
    qexError "unsupported flow kind: " & str & " (use wilson, symanzik, rect... or static...)"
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

proc freeProbe(geom: seq[int]; t: float): tuple[a: float, b: seq[float], c: float] =
  ## A0 = prod_mu a_mu with a_mu = (1/L_mu) sum_n exp(-2 t phat_n^2), and
  ## B0_mu = (1/2) c_mu prod_{nu != mu} a_nu with c_mu = (1/L_mu) sum_n phat_n^2 exp(-2 t phat_n^2),
  ## where phat_n^2 = 4 sin^2(pi n/L_mu). Continuous flow time, per point and colour.
  ## C0 = (1/V) sum_p lambda_p^2 exp(-2 t lambda_p), lambda_p = sum_mu phat_mu^2 (the free value of
  ## <|Delta chi|^2>): sum_mu e_mu prod_{nu != mu} a_nu + sum_{mu != nu} c_mu c_nu prod_{rho != mu,nu} a_rho,
  ## with e_mu = (1/L_mu) sum_n phat_n^4 exp(-2 t phat_n^2).
  let nd = geom.len
  var a, c, e = newSeq[float](nd)
  for mu in 0..<nd:
    let L = geom[mu]
    for n in 0..<L:
      let s = sin(PI*n.float/L.float)
      let p2 = 4.0*s*s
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

#[ flow ]#

proc runProbeFlow[G,V](u0: seq[G]; eta: seq[V]; etaNorm: seq[float]; groupOf, indexInGroup: seq[int];
                       tmaxOf: seq[float]; groupInfo: seq[string]; kind: FlowKind; c1: float;
                       meas: seq[MeasurementKind]; stepSizes, maxFlowTimes: seq[float]; withFree: bool;
                       nhypAlpha: seq[float]; gaugeLog, probeLog: File) =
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
    of WilsonFlow, StaticLinks: GaugeActionCoeffs(plaq: 1.0)
    of SymanzikFlow: Symanzik(1.0)
    of RectangleFlow: gaugeActRect(1.0, c1)
  let label = if kind == RectangleFlow: $kind & "(c1=" & $c1 & ")" else: $kind
  let staticLinks = kind == StaticLinks

  var u = u0.newOneOf()
  var p = u0.newOneOf()
  var f = u0.newOneOf()
  threads:
    for mu in 0..<nd: u[mu] := u0[mu]
  var smearedPlaquette = NaN
  if nhypAlpha.len > 0:
    if not staticLinks: qexError "nHYP smearing is available for static flows only"
    let coef = HypCoefs(alpha1: nhypAlpha[0], alpha2: nhypAlpha[1], alpha3: nhypAlpha[2])
    coef.smear(u0, u)
    let plq = u.plaq
    let nl = plq.len div 2
    smearedPlaquette = plq[0..<nl].sum + plq[nl..^1].sum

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
  var t = 0.0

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
    syncLinks()
    pf.setLinks(ul)
    pb.setLinks(ul)
    let ce = c*eps
    for k in 0..<ns:
      if t + eps > tmaxOf[k] + 1e-9: continue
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

  template measure() =
    if not staticLinks or t == 0.0:
      let gline = (if staticLinks: u0 else: u).gaugeLine(meas, t)
      gaugeLog.write gline
      echo gline.replace("FLOW", label).strip
    syncLinks()
    pf.setLinks(ul)
    pb.setLinks(ul)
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
    for k in 0..<ns:
      if t > tmaxOf[k] + 1e-9: continue
      let g = groupOf[k]
      let (a, bs, bt) = kinetic(chi[k], pf, etaNorm[k])
      asum[g] += a
      bsum[g] += bs + bt
      inc count[g]
      var values = @[a, bs, bt]
      if staticLinks:
        let c = secondMoment(chi[k], pf, pb, etaNorm[k])
        csum[g] += c
        values.add c
      if withFree:
        let (af, bfs, bft) = kinetic(chif[k], hf, etaNorm[k])
        afsum[g] += af
        bfsum[g] += bfs + bft
        values.add @[af, bfs, bft]
        if staticLinks: values.add secondMoment(chif[k], hf, hb, etaNorm[k])
      probeLog.write "PROBE " & ts & " " & $g & " " & $indexInGroup[k] & " " & values.map(sci).join(" ") & "\n"
    let (a0, b0mu, c0) = freeProbe(geom, t)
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
      let g2 = g2norm*(dp - d0)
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
      echo "PROBE ", label, " ", ts, " group ", g, " dP ", dp.formatFloat(ffDecimal, 12), " g2P ", g2.formatFloat(ffDecimal, 12)

  if staticLinks and nhypAlpha.len > 0:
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
  let cCol = if staticLinks: " C" else: ""
  let cfCol = if staticLinks: " C_free" else: ""
  if withFree:
    probeLog.write "# PROBE t group source A B_spatial B_temporal" & cCol & " A_free B_free_spatial B_free_temporal" & cfCol & "\n"
  else:
    probeLog.write "# PROBE t group source A B_spatial B_temporal" & cCol & "\n"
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

  measure()
  for i in 0..<stepSizes.len:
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
      measure()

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

  var u = newGaugeP(lo, gaugePrecision)
  echo "precision: gauge ", gaugePrecision, ", probe ", probePrecision
  if filename.len > 0: u.readGauge(filename & "_" & cfg & ".lat")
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
                 stepSizes, maxFlowTimes, withFree, nhypAlpha, gaugeLog, probeLog)
    gaugeLog.close()
    probeLog.close()

  qexFinalize()
