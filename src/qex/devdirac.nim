## Static staggered Dirac probe on GPUs: one GPU per MPI rank, many ranks per node, many nodes.
##
## The lattice is split over the ranks exactly as QEX's layout splits it (rank geometry from the
## JSON "rank-geometry", or QEX's default), so each rank's GPU holds the sites of its QEX rank. The
## probe operator is QEX's massless staggered D (physics/stagD: r = D x with the 1/2 included),
##
##   D x(n) = (1/2) sum_mu [ F_mu(n) x(n+mu) - F_mu(n-mu)^dag x(n-mu)
##                         + N_mu(n) x(n+3mu) - N_mu(n-3mu)^dag x(n-3mu) ],
##
## with the fermion links F (one-link: thin or nHYP links; HISQ: fat7 + U(3) projection + asqtad
## fat links) and, for HISQ only, the Naik links N, both with the staggered phases and boundary
## signs already in them. The links are static, so they are prepared once on the host by QEX and
## uploaded; the backward links that sit on the neighbouring rank (F at n - mu, N at n - 3mu across
## the boundary) are uploaded as small ghost-link arrays. Only probe vectors move during the flow.
##
## Communication. Two communicators: the world (all ranks) and the node (ranks with the same host
## name). Each rank drives the GPU numbered by its rank within the node, so every rank must see all
## GPUs of its node. A halo (depth 1 for one-link staggered,
## 3 for HISQ) goes to a neighbour on the same node by inter-process memory (CUDA/HIP IPC): the
## sending rank's pack kernel writes straight into the neighbour's ghost buffer, over NVLink on
## NVIDIA nodes, and the node's ranks then meet at a barrier of the node communicator. Halos to
## other nodes go through MPI on the world communicator, staged through pinned host memory or,
## with GPU-aware MPI, straight from device memory. The ghost buffers are double buffered, so a
## rank can write the next halo while a neighbour still reads the previous one. If the runtime
## refuses to map a neighbour's memory, that neighbour is served through MPI instead.
##
## Data layout on the GPU (local sites only, lexicographic, x fastest; Real = probe precision):
##   vectors      [source][2 Nc reals][site]
##   links F, N   [mu][2 Nc^2 reals][site]   (row-major colour matrix, re/im interleaved)
##   ghost links  [2 Nc^2 reals][layer][face site]
##   ghosts       [batch slot][2 Nc reals][layer][face site]
## Sources go through the kernels in batches of up to `probeBatch` (-d:probeBatch=N, default 4),
## so each link read serves every source of the batch.

import qex
import comms/mpi
import std/strutils
import devfield
export devfield

const
  precision {.strdefine.} = "D"
  probePrecision {.strdefine.} = precision
  devNc* {.intdefine: "nc".} = getDefaultNc()   ## colours, as QEX's -d:nc
  batch* {.intdefine: "probeBatch".} = 4         ## sources per kernel launch
  nq = 2*devNc            ## reals per colour vector
  nq2 = 2*devNc*devNc     ## reals per colour matrix

type
  Real* = (when probePrecision == "S": float32 else: float64)

  DevGeom* = object
    ## Local block of one rank, as kernels see it.
    L*, st*, F*: array[4, int]          ## extents, site strides, face volumes V/L_mu
    fst*: array[4, array[4, int]]       ## fst[mu][nu]: stride of x_nu in the face index of mu
    split*: array[4, bool]              ## direction mu is split over ranks (ghosts instead of wrap)
    V*, depth*: int                     ## local volume, halo depth

  DevLinks* = object
    fat*, lng*: DevArray[Real]          ## F and N (lng empty unless hisq)
    fatG*, lngG*: array[4, DevArray[Real]]  ## ghost links of split directions
    hisq*: bool

  GhostSet* = array[4, array[2, DevArray[Real]]]   ## [mu][0: from -mu neighbour, 1: from +mu]

  DevComm* = object
    world*, node*: MPI_Comm
    rank*, size*, nodeRank*, nodeSize*, nodeId*, device*: int

  Neighbour = object
    rank: int                           ## world rank
    onNode, ipcSend, ipcRecv: bool      ## same node; we write its ghost by IPC; it writes ours
    remote: array[2, DevArray[Real]]    ## its ghost buffer (per parity) that we write, if ipcSend

  DevDirac* = ref object
    comm*: DevComm
    geom*: DevGeom
    links*: DevLinks
    origin*: array[4, int]
    rankGeom*: array[4, int]
    nbr: array[4, array[2, Neighbour]]
    ghost: array[2, GhostSet]           ## [parity]
    sendBuf: array[4, array[2, DevArray[Real]]]
    hostSend, hostRecv: array[4, array[2, HostArray[Real]]]
    gpuAwareMpi*, nodeBarrier*: bool
    count: int                          ## halo exchanges so far (selects the parity)
    siteMap: seq[int32]                 ## QEX local site -> device site
    nsrc*: int
    x*, d*: DevArray[Real]              ## probe vectors and their RK3 increments (Chebyshev: v_k, v_{k-1})
    w: DevArray[Real]                   ## D x for one batch
    red: DevArray[float64]              ## per-site partial sums, [4 * slot + k][site] ([2 * slot + k] for chebStep)

template toGpu*(x: DevGeom | DevLinks): untyped = x
template getGpu*(x: DevGeom | DevLinks, g: DevGeom | DevLinks): untyped = g
template fromGpu*(x: DevGeom | DevLinks, g: DevGeom | DevLinks) = discard

proc mpiCheck(code: cint, what: string) =
  if code != 0: qexError "MPI " & what & " failed: " & $code

# ----------------------------------------------------------------------------- communicators

proc MPI_Get_processor_name(name: cstring, len: ptr cint): cint {.importc, header: "mpi.h".}

proc newDevComm*(ranksPerNode = 0): DevComm =
  ## World and node communicators; selects this rank's GPU. The ranks of a node are those with the
  ## same host name (MPI_COMM_TYPE_SHARED is not used: under some launchers, e.g. srun with PMIx,
  ## MPI does not learn which ranks share a node and puts every rank on a node of its own).
  ## ranksPerNode > 0 splits each node into groups of that many consecutive ranks (to run the
  ## inter-node code path on one machine); the GPU is still chosen by the rank within the host.
  result.world = MPI_COMM_WORLD
  var r, s: cint
  mpiCheck(MPI_Comm_rank(MPI_COMM_WORLD, addr r), "Comm_rank")
  mpiCheck(MPI_Comm_size(MPI_COMM_WORLD, addr s), "Comm_size")
  result.rank = r
  result.size = s
  const width = 256
  var name = newString(1024)
  var nlen: cint
  mpiCheck(MPI_Get_processor_name(name.cstring, addr nlen), "Get_processor_name")
  var mine = newString(width)
  for i in 0..<min(nlen.int, width - 1): mine[i] = name[i]
  var all = newString(width*s.int)
  mpiCheck(MPI_Allgather(addr mine[0], width, MPI_CHAR, addr all[0], width, MPI_CHAR, MPI_COMM_WORLD), "Allgather")
  var host = r.int   # lowest world rank on this host
  for q in 0..<s.int:
    if all[q*width ..< (q+1)*width] == mine:
      host = q
      break
  var hostComm: MPI_Comm
  mpiCheck(MPI_Comm_split(MPI_COMM_WORLD, cint host, r, addr hostComm), "Comm_split")
  var sr: cint
  mpiCheck(MPI_Comm_rank(hostComm, addr sr), "Comm_rank")
  let ndev = gpuDeviceCount()
  if ndev < 1: qexError "no GPU visible to rank " & $r
  result.device = sr.int mod ndev
  gpuSelect(result.device)
  if ranksPerNode > 0:
    mpiCheck(MPI_Comm_split(hostComm, cint(sr.int div ranksPerNode), sr, addr result.node), "Comm_split")
  else:
    result.node = hostComm
  var nr, ns: cint
  mpiCheck(MPI_Comm_rank(result.node, addr nr), "Comm_rank")
  mpiCheck(MPI_Comm_size(result.node, addr ns), "Comm_size")
  result.nodeRank = nr
  result.nodeSize = ns
  var leader: cint
  mpiCheck(MPI_Allreduce(addr r, addr leader, 1, MPI_INT, MPI_MIN, result.node), "Allreduce")
  result.nodeId = leader

proc allgatherInts(c: DevComm, mine: openArray[int]): seq[seq[int]] =
  var send = newSeq[cint](mine.len)
  for i, v in mine: send[i] = cint v
  var recv = newSeq[cint](mine.len * c.size)
  mpiCheck(MPI_Allgather(addr send[0], cint mine.len, MPI_INT, addr recv[0], cint mine.len, MPI_INT, c.world), "Allgather")
  result = newSeq[seq[int]](c.size)
  for r in 0..<c.size:
    for i in 0..<mine.len: result[r].add recv[r*mine.len + i].int

proc sumAll*(c: DevComm, x: var seq[float64]) =
  ## Sum over all ranks, in place.
  if x.len == 0: return
  var r = newSeq[float64](x.len)
  mpiCheck(MPI_Allreduce(addr x[0], addr r[0], cint x.len, MPI_DOUBLE, MPI_SUM, c.world), "Allreduce")
  x = r

proc maxAll(c: DevComm, comm: MPI_Comm, x: int): int =
  var a = cint x
  var r: cint
  mpiCheck(MPI_Allreduce(addr a, addr r, 1, MPI_INT, MPI_MAX, comm), "Allreduce")
  r.int

# ----------------------------------------------------------------------------- kernel building blocks
#
# Kernel bodies call these templates with every runtime value as an argument (devfield: values
# used only inside a template are not captured); the module constants below stay compile time,
# so the batch and colour loops unroll and the accumulators live in registers.

template coordOf(g: DevGeom, i, mu: int): int = (i div g.st[mu]) mod g.L[mu]

template faceOf(g: DevGeom, i, mu: int): int =
  (block:
    var f = 0
    for nu in 0..3:
      if nu != mu: f += coordOf(g, i, nu) * g.fst[mu][nu]
    f)

template mulAdd(acc: var array[nq, Real], u: array[nq2, Real], v: array[nq, Real]) =
  ## acc += u v
  for a in 0..<devNc:
    var re = acc[2*a]
    var im = acc[2*a+1]
    for b in 0..<devNc:
      let ur = u[2*(a*devNc+b)]
      let ui = u[2*(a*devNc+b)+1]
      re += ur*v[2*b] - ui*v[2*b+1]
      im += ur*v[2*b+1] + ui*v[2*b]
    acc[2*a] = re
    acc[2*a+1] = im

template adjMulSub(acc: var array[nq, Real], u: array[nq2, Real], v: array[nq, Real]) =
  ## acc -= u^dag v
  for a in 0..<devNc:
    var re = acc[2*a]
    var im = acc[2*a+1]
    for b in 0..<devNc:
      let ur = u[2*(b*devNc+a)]
      let ui = u[2*(b*devNc+a)+1]
      re -= ur*v[2*b] + ui*v[2*b+1]
      im -= ur*v[2*b+1] - ui*v[2*b]
    acc[2*a] = re
    acc[2*a+1] = im

template zeroAcc(acc: var array[batch, array[nq, Real]]) =
  for b in 0..<batch:
    for q in 0..<nq: acc[b][q] = Real(0)

template hopInto(acc: var array[batch, array[nq, Real]]; g: DevGeom; gh: GhostSet; x: DevArray[Real];
                 xoff: array[batch, int]; nb, i, mu: int; k: static int; lnk, lnkG: DevArray[Real]) =
  ## acc[b] += F x(i + k mu) - F(i - k mu)^dag x(i - k mu) for the k-hop links lnk (ghosts lnkG).
  block:
    let xm = coordOf(g, i, mu)
    var u {.noinit.}: array[nq2, Real]
    var v {.noinit.}: array[nq, Real]
    for e in 0..<nq2: u[e] = lnk[(mu*nq2 + e)*g.V + i]
    let yf = xm + k
    if yf < g.L[mu] or not g.split[mu]:
      let s = if yf < g.L[mu]: i + k*g.st[mu] else: i + (k - g.L[mu])*g.st[mu]
      for b in 0..<batch:
        if b < nb:
          for q in 0..<nq: v[q] = x[xoff[b] + q*g.V + s]
          mulAdd(acc[b], u, v)
    else:
      let qs = g.depth*g.F[mu]
      let gs = (yf - g.L[mu])*g.F[mu] + faceOf(g, i, mu)
      for b in 0..<batch:
        if b < nb:
          for q in 0..<nq: v[q] = gh[mu][1][(b*nq + q)*qs + gs]
          mulAdd(acc[b], u, v)
    let yb = xm - k
    if yb >= 0 or not g.split[mu]:
      let s = if yb >= 0: i - k*g.st[mu] else: i + (g.L[mu] - k)*g.st[mu]
      for e in 0..<nq2: u[e] = lnk[(mu*nq2 + e)*g.V + s]
      for b in 0..<batch:
        if b < nb:
          for q in 0..<nq: v[q] = x[xoff[b] + q*g.V + s]
          adjMulSub(acc[b], u, v)
    else:
      let f = faceOf(g, i, mu)
      for e in 0..<nq2: u[e] = lnkG[(e*k + yb + k)*g.F[mu] + f]
      let qs = g.depth*g.F[mu]
      let gs = (yb + g.depth)*g.F[mu] + f
      for b in 0..<batch:
        if b < nb:
          for q in 0..<nq: v[q] = gh[mu][0][(b*nq + q)*qs + gs]
          adjMulSub(acc[b], u, v)

template dirInto(acc: var array[batch, array[nq, Real]]; g: DevGeom; lk: DevLinks; gh: GhostSet;
                 x: DevArray[Real]; xoff: array[batch, int]; nb, i, mu: int) =
  ## acc += 2 D_mu x (the hops in direction mu, without the 1/2).
  hopInto(acc, g, gh, x, xoff, nb, i, mu, 1, lk.fat, lk.fatG[mu])
  if lk.hisq:
    hopInto(acc, g, gh, x, xoff, nb, i, mu, 3, lk.lng, lk.lngG[mu])

template siteDslash(i: int; g: DevGeom; lk: DevLinks; gh: GhostSet; x: DevArray[Real];
                    xoff: array[batch, int]; nb: int; w: DevArray[Real]) =
  ## w[slot b] = D x[b] at site i.
  var acc {.noinit.}: array[batch, array[nq, Real]]
  zeroAcc(acc)
  for mu in 0..3: dirInto(acc, g, lk, gh, x, xoff, nb, i, mu)
  for b in 0..<batch:
    if b < nb:
      for q in 0..<nq: w[(b*nq + q)*g.V + i] = Real(0.5)*acc[b][q]

template siteUpdate(i: int; g: DevGeom; lk: DevLinks; gh: GhostSet; w: DevArray[Real];
                    woff: array[batch, int]; nb: int; chi, dchi: DevArray[Real]; uoff: array[batch, int];
                    ce, a: Real) =
  ## dchi = ce D w + a dchi, chi += dchi at site i (one low-storage RK3 stage, with w = D chi).
  var acc {.noinit.}: array[batch, array[nq, Real]]
  zeroAcc(acc)
  for mu in 0..3: dirInto(acc, g, lk, gh, w, woff, nb, i, mu)
  for b in 0..<batch:
    if b < nb:
      for q in 0..<nq:
        let j = uoff[b] + q*g.V + i
        var dn = ce*(Real(0.5)*acc[b][q])
        if a != Real(0): dn += a*dchi[j]
        dchi[j] = dn
        chi[j] = chi[j] + dn

template siteMeasure(i: int; g: DevGeom; lk: DevLinks; gh: GhostSet; x: DevArray[Real];
                     xoff: array[batch, int]; nb: int; w: DevArray[Real]; red: DevArray[float64]) =
  ## w = D x and, per site, |x|^2, Re<D x, D_s x>, Re<D x, D_t x> (D_s: spatial hops, D_t: temporal)
  ## into red[4 b + 0, 1, 2].
  var accS {.noinit.}: array[batch, array[nq, Real]]
  var accT {.noinit.}: array[batch, array[nq, Real]]
  zeroAcc(accS)
  zeroAcc(accT)
  for mu in 0..2: dirInto(accS, g, lk, gh, x, xoff, nb, i, mu)
  dirInto(accT, g, lk, gh, x, xoff, nb, i, 3)
  for b in 0..<batch:
    if b < nb:
      var n2, rs, rt = 0.0
      for q in 0..<nq:
        let xv = float64(x[xoff[b] + q*g.V + i])
        let hs = Real(0.5)*accS[b][q]
        let ht = Real(0.5)*accT[b][q]
        let wv = hs + ht
        w[(b*nq + q)*g.V + i] = wv
        n2 += xv*xv
        rs += float64(wv)*float64(hs)
        rt += float64(wv)*float64(ht)
      red[(4*b)*g.V + i] = n2
      red[(4*b + 1)*g.V + i] = rs
      red[(4*b + 2)*g.V + i] = rt

template siteNorm(i: int; g: DevGeom; lk: DevLinks; gh: GhostSet; w: DevArray[Real];
                  woff: array[batch, int]; nb: int; red: DevArray[float64]) =
  ## |D w|^2 per site into red[4 b + 3].
  var acc {.noinit.}: array[batch, array[nq, Real]]
  zeroAcc(acc)
  for mu in 0..3: dirInto(acc, g, lk, gh, w, woff, nb, i, mu)
  for b in 0..<batch:
    if b < nb:
      var c = 0.0
      for q in 0..<nq:
        let pv = float64(Real(0.5)*acc[b][q])
        c += pv*pv
      red[(4*b + 3)*g.V + i] = c

template siteCheb(i: int; g: DevGeom; lk: DevLinks; gh: GhostSet; w: DevArray[Real];
                  woff: array[batch, int]; nb: int; x, d: DevArray[Real]; xoff: array[batch, int];
                  s, a1, a2: Real; red: DevArray[float64]) =
  ## d = s D w + a1 x + a2 d at site i (with w = D x, so s D^2 x), and per site |d|^2 and Re<d, x>
  ## into red[2 b], red[2 b + 1] (one step of the Chebyshev recurrence, or of the power iteration).
  var acc {.noinit.}: array[batch, array[nq, Real]]
  zeroAcc(acc)
  for mu in 0..3: dirInto(acc, g, lk, gh, w, woff, nb, i, mu)
  for b in 0..<batch:
    if b < nb:
      var n2, rx = 0.0
      for q in 0..<nq:
        let j = xoff[b] + q*g.V + i
        let xv = x[j]
        var dn = s*(Real(0.5)*acc[b][q]) + a1*xv
        if a2 != Real(0): dn += a2*d[j]
        d[j] = dn
        n2 += float64(dn)*float64(dn)
        rx += float64(dn)*float64(xv)
      red[(2*b)*g.V + i] = n2
      red[(2*b + 1)*g.V + i] = rx

template sitePack(t: int; g: DevGeom; mu, dir: int; x: DevArray[Real]; xoff: array[batch, int];
                  nb: int; dst: DevArray[Real]) =
  ## Halo element t of direction mu: dir 0 sends the layers x_mu = 0 ..< depth to the -mu
  ## neighbour, dir 1 the layers L - depth ..< L to the +mu neighbour.
  let fsz = g.F[mu]
  let j = t div fsz
  let f = t mod fsz
  let xm = if dir == 0: j else: g.L[mu] - g.depth + j
  var s = xm*g.st[mu]
  var r = f
  for nu in 0..3:
    if nu != mu:
      s += (r mod g.L[nu])*g.st[nu]
      r = r div g.L[nu]
  for b in 0..<batch:
    if b < nb:
      for q in 0..<nq: dst[((b*nq + q)*g.depth + j)*fsz + f] = x[xoff[b] + q*g.V + s]

# ----------------------------------------------------------------------------- setup

proc ghostLen(op: DevDirac, mu: int): int = batch*nq*op.geom.depth*op.geom.F[mu]

proc newDevDirac*(comm: DevComm; lo: Layout; hisq: bool; nsrc: int; ipc = true;
                  gpuAwareMpi = false): DevDirac =
  ## The GPU operator for QEX layout lo, with room for nsrc probe vectors.
  if lo.nDim != 4: qexError "the GPU Dirac probe needs four dimensions"
  if lo.nranks != comm.size:
    qexError "QEX layout has " & $lo.nranks & " ranks, MPI world " & $comm.size
  result = DevDirac(comm: comm, gpuAwareMpi: gpuAwareMpi, nsrc: nsrc)
  var g: DevGeom
  g.depth = if hisq: 3 else: 1
  g.V = 1
  for mu in 0..3:
    g.L[mu] = lo.localGeom[mu]
    result.rankGeom[mu] = lo.rankGeom[mu]
    g.split[mu] = lo.rankGeom[mu] > 1
    g.st[mu] = g.V
    g.V *= g.L[mu]
    if g.L[mu] < g.depth:
      qexError "local extent " & $g.L[mu] & " in direction " & $mu & " is below the halo depth " & $g.depth
  for mu in 0..3:
    g.F[mu] = g.V div g.L[mu]
    var s = 1
    for nu in 0..3:
      if nu != mu:
        g.fst[mu][nu] = s
        s *= g.L[nu]
  if g.V > high(int32): qexError "local volume too large for one GPU"
  result.geom = g

  # QEX local site -> device site, and this rank's origin
  if lo.nSites != g.V: qexError "QEX local sites " & $lo.nSites & " != local volume " & $g.V
  result.siteMap = newSeq[int32](lo.nSites)
  var mn = [high(int), high(int), high(int), high(int)]
  for s in 0..<lo.nSites:
    var c: array[4, cint]
    lo.coord(c, s)
    for mu in 0..3: mn[mu] = min(mn[mu], c[mu].int)
  result.origin = mn
  for s in 0..<lo.nSites:
    var c: array[4, cint]
    lo.coord(c, s)
    var i = 0
    for mu in 0..3: i += (c[mu].int - mn[mu])*g.st[mu]
    result.siteMap[s] = int32 i

  # neighbours from everybody's origin and node
  let all = comm.allgatherInts([mn[0], mn[1], mn[2], mn[3], comm.nodeId])
  let geom = lo.physGeom
  for mu in 0..3:
    if not g.split[mu]: continue
    for dir in 0..1:
      var want = mn
      want[mu] = (mn[mu] + (if dir == 1: g.L[mu] else: geom[mu] - g.L[mu])) mod geom[mu]
      var found = -1
      for r in 0..<comm.size:
        if all[r][0..3] == @want: found = r
      if found < 0: qexError "no neighbour in direction " & $mu & " " & $dir
      result.nbr[mu][dir].rank = found
      result.nbr[mu][dir].onNode = all[found][4] == comm.nodeId

  # ghost buffers, MPI buffers
  for p in 0..1:
    for mu in 0..3:
      if g.split[mu]:
        for gi in 0..1: result.ghost[p][mu][gi] = newDevArray[Real](result.ghostLen(mu))
  for mu in 0..3:
    if not g.split[mu]: continue
    for dir in 0..1:
      result.sendBuf[mu][dir] = newDevArray[Real](result.ghostLen(mu))

  # inter-process memory with the neighbours on this node
  let tagHandle = 1000
  let tagFlag = 2000
  var reqs: seq[MPI_Request]
  var handles: array[4, array[2, array[2, IpcHandle]]]       # [mu][dir][parity] received
  var mine: array[4, array[2, array[2, IpcHandle]]]          # [mu][ghost][parity] sent
  for mu in 0..3:
    if not g.split[mu]: continue
    for dir in 0..1:
      let n = result.nbr[mu][dir]
      if not (ipc and n.onNode): continue
      var req: MPI_Request
      # the neighbour in direction dir writes our ghost dir; we write its ghost 1 - dir
      for p in 0..1: mine[mu][dir][p] = ipcHandle(result.ghost[p][mu][dir])
      mpiCheck(MPI_Isend(addr mine[mu][dir], cint sizeof(mine[mu][dir]), MPI_BYTE, cint n.rank,
                         cint(tagHandle + 2*mu + dir), comm.world, addr req), "Isend")
      reqs.add req
      mpiCheck(MPI_Irecv(addr handles[mu][dir], cint sizeof(handles[mu][dir]), MPI_BYTE, cint n.rank,
                         cint(tagHandle + 2*mu + 1 - dir), comm.world, addr req), "Irecv")
      reqs.add req
  if reqs.len > 0:
    mpiCheck(MPI_Waitall(cint reqs.len, addr reqs[0], MPI_STATUSES_IGNORE), "Waitall")
  reqs.setLen 0
  var okSend, okRecv: array[4, array[2, cint]]
  for mu in 0..3:
    if not g.split[mu]: continue
    for dir in 0..1:
      if not (ipc and result.nbr[mu][dir].onNode): continue
      var ok = true
      for p in 0..1:
        var okp: bool
        result.nbr[mu][dir].remote[p] = ipcOpen[Real](handles[mu][dir][p], result.ghostLen(mu), okp)
        ok = ok and okp
      okSend[mu][dir] = cint ok
      var req: MPI_Request
      mpiCheck(MPI_Isend(addr okSend[mu][dir], 1, MPI_INT, cint result.nbr[mu][dir].rank,
                         cint(tagFlag + 2*mu + dir), comm.world, addr req), "Isend")
      reqs.add req
      mpiCheck(MPI_Irecv(addr okRecv[mu][dir], 1, MPI_INT, cint result.nbr[mu][dir].rank,
                         cint(tagFlag + 2*mu + 1 - dir), comm.world, addr req), "Irecv")
      reqs.add req
  if reqs.len > 0:
    mpiCheck(MPI_Waitall(cint reqs.len, addr reqs[0], MPI_STATUSES_IGNORE), "Waitall")
  var anyIpc = 0
  for mu in 0..3:
    if not g.split[mu]: continue
    for dir in 0..1:
      if not (ipc and result.nbr[mu][dir].onNode): continue
      result.nbr[mu][dir].ipcSend = okSend[mu][dir] != 0
      result.nbr[mu][dir].ipcRecv = okRecv[mu][dir] != 0
      if result.nbr[mu][dir].ipcSend or result.nbr[mu][dir].ipcRecv: anyIpc = 1
      if not result.nbr[mu][dir].ipcSend:
        for p in 0..1: result.nbr[mu][dir].remote[p].ipcClose
  result.nodeBarrier = comm.maxAll(comm.node, anyIpc) != 0

  if not gpuAwareMpi:
    for mu in 0..3:
      if not g.split[mu]: continue
      for dir in 0..1:
        if not result.nbr[mu][dir].ipcSend: result.hostSend[mu][dir] = newHostArray[Real](result.ghostLen(mu))
        if not result.nbr[mu][dir].ipcRecv: result.hostRecv[mu][dir] = newHostArray[Real](result.ghostLen(mu))

  result.x = newDevArray[Real](nsrc*nq*g.V)
  result.d = newDevArray[Real](nsrc*nq*g.V)
  result.d.zero
  result.w = newDevArray[Real](batch*nq*g.V)
  result.red = newDevArray[float64](4*batch*g.V)

proc free*(op: DevDirac) =
  ## Unmaps the neighbours' memory and frees everything (collective over the world).
  mpiCheck(MPI_Barrier(op.comm.world), "Barrier")
  for mu in 0..3:
    for dir in 0..1:
      for p in 0..1: op.nbr[mu][dir].remote[p].ipcClose
  mpiCheck(MPI_Barrier(op.comm.world), "Barrier")
  for p in 0..1:
    for mu in 0..3:
      for gi in 0..1: op.ghost[p][mu][gi].free
  for mu in 0..3:
    for dir in 0..1:
      op.sendBuf[mu][dir].free
      op.hostSend[mu][dir].free
      op.hostRecv[mu][dir].free
    op.links.fatG[mu].free
    op.links.lngG[mu].free
  op.links.fat.free
  op.links.lng.free
  op.x.free
  op.d.free
  op.w.free
  op.red.free

proc describe*(op: DevDirac): string =
  ## One line per rank (gathered on rank 0 by the caller's echo): node, GPU, block, halo paths.
  let g = op.geom
  var paths: seq[string]
  for mu in 0..3:
    if not g.split[mu]: continue
    for dir in 0..1:
      let n = op.nbr[mu][dir]
      let how = if n.ipcSend and n.ipcRecv: "ipc" elif n.onNode: "node-mpi" else: "mpi"
      paths.add $mu & (if dir == 0: "-" else: "+") & ":" & $n.rank & "/" & how
  "rank " & $op.comm.rank & " node " & $op.comm.nodeId & "." & $op.comm.nodeRank & " gpu " &
    $op.comm.device & " origin " & $op.origin & " block " & $g.L & " halos " & paths.join(" ")

proc describeAll*(op: DevDirac): seq[string] =
  ## describe() of every rank, in rank order, on every rank.
  const width = 1024
  var mine = newString(width)
  let d = op.describe()
  for i in 0..<min(d.len, width - 1): mine[i] = d[i]
  var all = newString(width*op.comm.size)
  mpiCheck(MPI_Allgather(addr mine[0], width, MPI_CHAR, addr all[0], width, MPI_CHAR, op.comm.world), "Allgather")
  for r in 0..<op.comm.size:
    result.add $cast[cstring](addr all[r*width])

# ----------------------------------------------------------------------------- host transfers

proc uploadField[G](op: DevDirac; dst: var DevArray[Real]; src: seq[G]) =
  ## dst[mu][e][site] from the QEX matrix fields src[mu].
  let V = op.geom.V
  dst = newDevArray[Real](4*nq2*V)
  var buf = newSeq[Real](nq2*V)
  let bp = cast[ptr UncheckedArray[Real]](addr buf[0])
  let map = cast[ptr UncheckedArray[int32]](addr op.siteMap[0])
  for mu in 0..3:
    let f = src[mu]
    threads:
      for s in f.sites:
        let i = map[s].int
        var m {.noinit.}: DColorMatrix
        m := f{s}
        for a in 0..<devNc:
          for b in 0..<devNc:
            bp[(2*(a*devNc + b))*V + i] = Real(m[a,b].re)
            bp[(2*(a*devNc + b) + 1)*V + i] = Real(m[a,b].im)
    dst.toDevice(buf, mu*nq2*V)

proc uploadGhostLinks[G](op: DevDirac; dst: var array[4, DevArray[Real]]; src: seq[G]; k: int) =
  ## For each split mu: dst[mu][(e k + j) F + f] = src_mu(x - k mu) at the local sites x with
  ## x_mu = j < k (face index f), i.e. the links of the -mu neighbour that the backward hops use.
  let g = op.geom
  var t = src[0].newOneOf()
  let map = cast[ptr UncheckedArray[int32]](addr op.siteMap[0])
  for mu in 0..3:
    if not g.split[mu]: continue
    let sm = src[mu]
    threads:
      shift(t, mu, -k, sm)
    let fmu = g.F[mu]
    var buf = newSeq[Real](nq2*k*fmu)
    let bp = cast[ptr UncheckedArray[Real]](addr buf[0])
    threads:
      for s in t.sites:
        let i = map[s].int
        let j = coordOf(g, i, mu)
        if j < k:
          let f = faceOf(g, i, mu)
          var m {.noinit.}: DColorMatrix
          m := t{s}
          for a in 0..<devNc:
            for b in 0..<devNc:
              let e = 2*(a*devNc + b)
              bp[(e*k + j)*fmu + f] = Real(m[a,b].re)
              bp[((e+1)*k + j)*fmu + f] = Real(m[a,b].im)
    dst[mu] = newDevArray[Real](buf.len)
    dst[mu].toDevice buf

proc uploadLinks*[G](op: DevDirac; fl, ll: seq[G]) =
  ## Fermion links fl (phases and boundary signs in) from QEX fields; ll: HISQ Naik links, or
  ## empty for one-link staggered.
  op.links.hisq = ll.len > 0
  if op.links.hisq != (op.geom.depth == 3):
    qexError "uploadLinks: Naik links and halo depth disagree"
  op.uploadField(op.links.fat, fl)
  op.uploadGhostLinks(op.links.fatG, fl, 1)
  if op.links.hisq:
    op.uploadField(op.links.lng, ll)
    op.uploadGhostLinks(op.links.lngG, ll, 3)

proc uploadSource*[F](op: DevDirac, k: int, eta: F) =
  ## Probe vector k = eta (a QEX colour vector field); its RK3 increment is zeroed.
  let V = op.geom.V
  var buf = newSeq[Real](nq*V)
  let bp = cast[ptr UncheckedArray[Real]](addr buf[0])
  let map = cast[ptr UncheckedArray[int32]](addr op.siteMap[0])
  threads:
    for s in eta.sites:
      let i = map[s].int
      var v {.noinit.}: DColorVector
      v := eta{s}
      for c in 0..<devNc:
        bp[(2*c)*V + i] = Real(v[c].re)
        bp[(2*c + 1)*V + i] = Real(v[c].im)
  op.x.toDevice(buf, k*nq*V)
  var z = newSeq[Real](nq*V)
  op.d.toDevice(z, k*nq*V)

proc downloadVector[F](op: DevDirac, src: DevArray[Real], offset: int, dst: F) =
  ## dst = src[offset ..] (one vector); single threaded, since a site write can touch a SIMD
  ## block that other sites share.
  let V = op.geom.V
  var buf = newSeq[Real](nq*V)
  buf.toHost(src, offset)
  for s in 0..<op.siteMap.len:
    let i = op.siteMap[s].int
    var v {.noinit.}: DColorVector
    for c in 0..<devNc:
      v[c] := newComplex(float64(buf[(2*c)*V + i]), float64(buf[(2*c + 1)*V + i]))
    dst{s} := v

# ----------------------------------------------------------------------------- halo exchange

proc pack(op: DevDirac, mu, dir: int, x: DevArray[Real], xoff: array[batch, int], nb: int,
          dst: DevArray[Real]) =
  let g = op.geom
  devFor(g.depth*g.F[mu], t):
    sitePack(t, g, mu, dir, x, xoff, nb, dst)

proc exchange(op: DevDirac, x: DevArray[Real], xoff: array[batch, int], nb: int): GhostSet =
  ## Fills the ghosts of the batch x[xoff[b]], b < nb, and returns them.
  let p = op.count and 1
  inc op.count
  let g = op.geom
  var reqs: seq[MPI_Request]
  var staged: seq[(int, int, int)]
  for mu in 0..3:
    if not g.split[mu]: continue
    let bytes = nb*nq*g.depth*g.F[mu]*sizeof(Real)
    for gi in 0..1:
      let n = op.nbr[mu][gi]
      if n.ipcRecv: continue
      let buf = if op.gpuAwareMpi: pointer(op.ghost[p][mu][gi].p) else: pointer(op.hostRecv[mu][gi].p)
      var req: MPI_Request
      mpiCheck(MPI_Irecv(buf, cint bytes, MPI_BYTE, cint n.rank, cint(2*mu + gi), op.comm.world, addr req), "Irecv")
      reqs.add req
      if not op.gpuAwareMpi: staged.add (mu, gi, bytes)
  for mu in 0..3:
    if not g.split[mu]: continue
    for dir in 0..1:
      let n = op.nbr[mu][dir]
      op.pack(mu, dir, x, xoff, nb, if n.ipcSend: n.remote[p] else: op.sendBuf[mu][dir])
  devSync()
  for mu in 0..3:
    if not g.split[mu]: continue
    let bytes = nb*nq*g.depth*g.F[mu]*sizeof(Real)
    for dir in 0..1:
      let n = op.nbr[mu][dir]
      if n.ipcSend: continue
      var buf = pointer(op.sendBuf[mu][dir].p)
      if not op.gpuAwareMpi:
        copyBytesD2H(op.hostSend[mu][dir].p, op.sendBuf[mu][dir].p, bytes)
        buf = op.hostSend[mu][dir].p
      var req: MPI_Request
      # what we send down lands in the neighbour's ghost 1, what we send up in its ghost 0
      mpiCheck(MPI_Isend(buf, cint bytes, MPI_BYTE, cint n.rank, cint(2*mu + 1 - dir), op.comm.world, addr req), "Isend")
      reqs.add req
  if reqs.len > 0:
    mpiCheck(MPI_Waitall(cint reqs.len, addr reqs[0], MPI_STATUSES_IGNORE), "Waitall")
  for (mu, gi, bytes) in staged:
    copyBytesH2D(op.ghost[p][mu][gi].p, op.hostRecv[mu][gi].p, bytes)
  if op.nodeBarrier:
    mpiCheck(MPI_Barrier(op.comm.node), "Barrier")
  op.ghost[p]

# ----------------------------------------------------------------------------- operator

proc batches(srcs: seq[int]): seq[seq[int]] =
  var i = 0
  while i < srcs.len:
    result.add srcs[i ..< min(i + batch, srcs.len)]
    i += batch

proc offsets(op: DevDirac, srcs: seq[int]): array[batch, int] =
  for b, k in srcs: result[b] = k*nq*op.geom.V

proc slotOffsets(op: DevDirac): array[batch, int] =
  for b in 0..<batch: result[b] = b*nq*op.geom.V

proc applyD(op: DevDirac, w, x: DevArray[Real], xoff: array[batch, int], nb: int) =
  let gh = op.exchange(x, xoff, nb)
  let g = op.geom
  let lk = op.links
  devFor(g.V, i):
    siteDslash(i, g, lk, gh, x, xoff, nb, w)

proc stage*(op: DevDirac, srcs: seq[int], c, a, eps: float) =
  ## One low-storage RK3 stage of d psi/dt = D^2 psi for the given sources:
  ## d = c eps D^2 psi + a d, psi += d.
  let ce = Real(c*eps)
  let ar = Real(a)
  let woff = op.slotOffsets()
  for bt in batches(srcs):
    let nb = bt.len
    let xoff = op.offsets(bt)
    op.applyD(op.w, op.x, xoff, nb)
    let gh = op.exchange(op.w, woff, nb)
    let g = op.geom
    let lk = op.links
    let w = op.w
    let chi = op.x
    let dchi = op.d
    devFor(g.V, i):
      siteUpdate(i, g, lk, gh, w, woff, nb, chi, dchi, xoff, ce, ar)

proc measure*(op: DevDirac, srcs: seq[int]): seq[array[4, float64]] =
  ## Per source, summed over the lattice: |psi|^2, Re<D psi, D_s psi>, Re<D psi, D_t psi>,
  ## |D^2 psi|^2 (D_s, D_t: spatial and temporal hops, each with its 1/2).
  var sums: seq[float64]
  let woff = op.slotOffsets()
  for bt in batches(srcs):
    let nb = bt.len
    let xoff = op.offsets(bt)
    let g = op.geom
    let lk = op.links
    let x = op.x
    let w = op.w
    let red = op.red
    let gh1 = op.exchange(x, xoff, nb)
    devFor(g.V, i):
      siteMeasure(i, g, lk, gh1, x, xoff, nb, w, red)
    let gh2 = op.exchange(w, woff, nb)
    devFor(g.V, i):
      siteNorm(i, g, lk, gh2, w, woff, nb, red)
    sums.add segmentSums(red, 0, 4*nb, g.V)
  op.comm.sumAll(sums)
  result = newSeq[array[4, float64]](srcs.len)
  for k in 0..<srcs.len:
    for j in 0..3: result[k][j] = sums[4*k + j]

proc chebStep*(op: DevDirac, srcs: seq[int], s, a1, a2: float): seq[array[2, float64]] =
  ## For the given sources, with x the probe vectors and d their second vectors:
  ## d = s D^2 x + a1 x + a2 d, and per source, summed over the lattice, |d|^2 and Re<d, x>.
  var sums: seq[float64]
  let woff = op.slotOffsets()
  let sr = Real(s)
  let a1r = Real(a1)
  let a2r = Real(a2)
  for bt in batches(srcs):
    let nb = bt.len
    let xoff = op.offsets(bt)
    op.applyD(op.w, op.x, xoff, nb)
    let gh = op.exchange(op.w, woff, nb)
    let g = op.geom
    let lk = op.links
    let w = op.w
    let x = op.x
    let d = op.d
    let red = op.red
    devFor(g.V, i):
      siteCheb(i, g, lk, gh, w, woff, nb, x, d, xoff, sr, a1r, a2r, red)
    sums.add segmentSums(red, 0, 2*nb, g.V)
  op.comm.sumAll(sums)
  result = newSeq[array[2, float64]](srcs.len)
  for k in 0..<srcs.len:
    result[k] = [sums[2*k], sums[2*k + 1]]

proc swapVectors*(op: DevDirac) =
  ## Exchanges x and d of every source (the Chebyshev recurrence moves v_{k+1} from d to x).
  swap(op.x, op.d)

proc dslashOf*[F](op: DevDirac, k: int, dst: F) =
  ## dst = D psi_k, computed on the GPU (for checks against QEX).
  op.applyD(op.w, op.x, op.offsets(@[k]), 1)
  op.downloadVector(op.w, 0, dst)

proc vectorOf*[F](op: DevDirac, k: int, dst: F) =
  ## dst = psi_k (for checks).
  op.downloadVector(op.x, k*nq*op.geom.V, dst)
