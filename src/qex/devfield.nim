## GPU runtime for probeflow: device arrays, kernels, reductions, inter-process memory.
##
## The kernels are Nim code run through QEX's onGpu macro, so one source builds for AMD GPUs with
## hipcc (-d:gpu=hip, QEX backend/hipbe) and for NVIDIA GPUs with nvcc (-d:gpu=cuda, QEX
## backend/cudabe). Everything that differs between the two runtimes is in the C++ block emitted
## below: device memory, copies, pinned host memory, inter-process (IPC) memory handles and the
## segmented sum (hipCUB / CUB). All kernels, copies and reductions use the default stream, so they
## run in program order; host-side copies (toHost, toDevice) wait for the kernels before them.
##
## A kernel body (devFor) may use only plain values of the enclosing proc: numbers, bools,
## DevArrays, fixed-size arrays and the plain objects that declare toGpu/getGpu/fromGpu below.
## Every such value must appear by name in the kernel body; values used only inside a template
## that the body calls are not captured.

import qex

const gpu* {.strdefine.} = ""   ## -d:gpu=hip or -d:gpu=cuda

when gpu == "hip":
  {.emit: """/*INCLUDESECTION*/
#include <cstring>
#include <hip/hip_runtime.h>
#include <hipcub/hipcub.hpp>
#define PF_API(name) hip##name
#define PF_DEVICE_PROP hipDeviceProp_t
namespace pfcub = hipcub;
static inline int pfHostAlloc(void** p, size_t n) { return (int)hipHostMalloc(p, n, 0); }
static inline int pfHostFree(void* p) { return (int)hipHostFree(p); }
""".}
  import backend/[hip, hipbe]
  export hipbe
elif gpu == "cuda":
  {.emit: """/*INCLUDESECTION*/
#include <cstring>
#include <cuda_runtime.h>
#include <cub/cub.cuh>
#define PF_API(name) cuda##name
#define PF_DEVICE_PROP cudaDeviceProp
namespace pfcub = cub;
static inline int pfHostAlloc(void** p, size_t n) { return (int)cudaMallocHost(p, n); }
static inline int pfHostFree(void* p) { return (int)cudaFreeHost(p); }
""".}
  import backend/[cuda, cudabe]
  export cudabe
else:
  {.error: "devfield needs -d:gpu=hip or -d:gpu=cuda".}

{.emit: """/*INCLUDESECTION*/
static inline int pfMalloc(void** p, size_t n) { return (int)PF_API(Malloc)(p, n); }
static inline int pfFree(void* p) { return (int)PF_API(Free)(p); }
static inline int pfMemset0(void* p, size_t n) { return (int)PF_API(Memset)(p, 0, n); }
static inline int pfCopyH2D(void* d, const void* s, size_t n) { return (int)PF_API(Memcpy)(d, s, n, PF_API(MemcpyHostToDevice)); }
static inline int pfCopyD2H(void* d, const void* s, size_t n) { return (int)PF_API(Memcpy)(d, s, n, PF_API(MemcpyDeviceToHost)); }
static inline int pfCopyD2D(void* d, const void* s, size_t n) { return (int)PF_API(Memcpy)(d, s, n, PF_API(MemcpyDeviceToDevice)); }
static inline int pfSync() { return (int)PF_API(DeviceSynchronize)(); }
static inline int pfLastError() { return (int)PF_API(GetLastError)(); }
static inline const char* pfErrorString(int e) { return PF_API(GetErrorString)((PF_API(Error_t))e); }
static inline int pfDeviceCount(int* n) { return (int)PF_API(GetDeviceCount)(n); }
static inline int pfSetDevice(int d) { return (int)PF_API(SetDevice)(d); }
static inline int pfDeviceName(int d, char* s, int n) {
  PF_DEVICE_PROP p; int e = (int)PF_API(GetDeviceProperties)(&p, d);
  strncpy(s, p.name, n - 1); s[n - 1] = 0; return e; }
static inline int pfPciBusId(int d, char* s, int n) { return (int)PF_API(DeviceGetPCIBusId)(s, n, d); }
static inline int pfIpcHandleBytes() { return (int)sizeof(PF_API(IpcMemHandle_t)); }
static inline int pfIpcGet(void* h, void* p) { return (int)PF_API(IpcGetMemHandle)((PF_API(IpcMemHandle_t)*)h, p); }
static inline int pfIpcOpen(void** p, const void* h) {
  PF_API(IpcMemHandle_t) hh; memcpy(&hh, h, sizeof(hh));
  return (int)PF_API(IpcOpenMemHandle)(p, hh, PF_API(IpcMemLazyEnablePeerAccess)); }
static inline int pfIpcClose(void* p) { return (int)PF_API(IpcCloseMemHandle)(p); }
static inline int pfSegSum(void* tmp, size_t* bytes, void* in, void* out, int nseg, void* off) {
  const double* x = (const double*)in; const int* o = (const int*)off;
  return (int)pfcub::DeviceSegmentedReduce::Sum(tmp, *bytes, x, (double*)out, nseg, o, o + 1); }
""".}

proc pfMalloc(p: ptr pointer, n: csize_t): cint {.importc, nodecl.}
proc pfFree(p: pointer): cint {.importc, nodecl.}
proc pfMemset0(p: pointer, n: csize_t): cint {.importc, nodecl.}
proc pfCopyH2D(d, s: pointer, n: csize_t): cint {.importc, nodecl.}
proc pfCopyD2H(d, s: pointer, n: csize_t): cint {.importc, nodecl.}
proc pfCopyD2D(d, s: pointer, n: csize_t): cint {.importc, nodecl.}
proc pfSync(): cint {.importc, nodecl.}
proc pfLastError(): cint {.importc, nodecl.}
proc pfErrorString(e: cint): cstring {.importc, nodecl.}
proc pfDeviceCount(n: ptr cint): cint {.importc, nodecl.}
proc pfSetDevice(d: cint): cint {.importc, nodecl.}
proc pfDeviceName(d: cint, s: cstring, n: cint): cint {.importc, nodecl.}
proc pfPciBusId(d: cint, s: cstring, n: cint): cint {.importc, nodecl.}
proc pfHostAlloc(p: ptr pointer, n: csize_t): cint {.importc, nodecl.}
proc pfHostFree(p: pointer): cint {.importc, nodecl.}
proc pfIpcHandleBytes(): cint {.importc, nodecl.}
proc pfIpcGet(h: pointer, p: pointer): cint {.importc, nodecl.}
proc pfIpcOpen(p: ptr pointer, h: pointer): cint {.importc, nodecl.}
proc pfIpcClose(p: pointer): cint {.importc, nodecl.}
proc pfSegSum(tmp: pointer, bytes: ptr csize_t, inp, outp: pointer, nseg: cint, off: pointer): cint {.importc, nodecl.}

proc check(code: cint, what: string) =
  if code != 0: qexError what & ": " & $pfErrorString(code)

# ----------------------------------------------------------------------------- devices

proc gpuDeviceCount*(): int =
  var n: cint
  check(pfDeviceCount(addr n), "device count")
  n.int

proc gpuSelect*(device: int) =
  check(pfSetDevice(device.cint), "set device " & $device)

proc gpuName*(device: int): string =
  var s = newString(256)
  check(pfDeviceName(device.cint, s.cstring, 256), "device properties")
  $s.cstring

proc gpuBusId*(device: int): string =
  var s = newString(64)
  check(pfPciBusId(device.cint, s.cstring, 64), "PCI bus id")
  $s.cstring

proc devSync*() = check(pfSync(), "device synchronize")

# ----------------------------------------------------------------------------- device arrays

type
  DevArray*[T] = object
    ## n elements of T in GPU memory. A plain value: copying it copies the pointer, not the data.
    p*: ptr UncheckedArray[T]
    n*: int
  DevPlain* = SomeNumber | bool | enum | array | DevArray | tuple
    ## Values a kernel may capture: passed to the kernel by value, never copied back.

template toGpu*(x: DevPlain): untyped = x
template getGpu*(x: DevPlain, g: DevPlain): untyped = g
template fromGpu*(x: DevPlain, g: DevPlain) = discard

template `[]`*[T](x: DevArray[T], i: SomeInteger): untyped = x.p[i]
template `[]=`*[T](x: DevArray[T], i: SomeInteger, v: T) = x.p[i] = v

var devBytes* = 0   ## bytes held by newDevArray on this rank

proc newDevArray*[T](n: int): DevArray[T] =
  result.n = n
  if n > 0:
    var p: pointer
    check(pfMalloc(addr p, csize_t(n * sizeof(T))), "device allocation of " & $(n * sizeof(T)) & " bytes")
    result.p = cast[ptr UncheckedArray[T]](p)
    devBytes += n * sizeof(T)

proc free*[T](x: var DevArray[T]) =
  if x.p != nil:
    check(pfFree(x.p), "device free")
    devBytes -= x.n * sizeof(T)
  x.p = nil
  x.n = 0

proc zero*[T](x: DevArray[T]) =
  if x.n > 0: check(pfMemset0(x.p, csize_t(x.n * sizeof(T))), "device memset")

proc toDevice*[T](dst: DevArray[T], src: openArray[T], offset = 0) =
  ## dst[offset ..< offset + src.len] = src.
  doAssert offset + src.len <= dst.n
  if src.len > 0:
    check(pfCopyH2D(addr dst.p[offset], unsafeAddr src[0], csize_t(src.len * sizeof(T))), "copy to device")

proc toHost*[T](dst: var openArray[T], src: DevArray[T], offset = 0) =
  ## dst = src[offset ..< offset + dst.len].
  doAssert offset + dst.len <= src.n
  if dst.len > 0:
    check(pfCopyD2H(addr dst[0], addr src.p[offset], csize_t(dst.len * sizeof(T))), "copy to host")

proc copyBytesD2H*(dst, src: pointer, bytes: int) =
  if bytes > 0: check(pfCopyD2H(dst, src, csize_t bytes), "copy to host")

proc copyBytesH2D*(dst, src: pointer, bytes: int) =
  if bytes > 0: check(pfCopyH2D(dst, src, csize_t bytes), "copy to device")

proc copyBytesD2D*(dst, src: pointer, bytes: int) =
  if bytes > 0: check(pfCopyD2D(dst, src, csize_t bytes), "device copy")

# ----------------------------------------------------------------------------- pinned host memory

type HostArray*[T] = object
  ## n elements of T in page-locked host memory (staging buffers for MPI).
  p*: ptr UncheckedArray[T]
  n*: int

proc newHostArray*[T](n: int): HostArray[T] =
  result.n = n
  if n > 0:
    var p: pointer
    check(pfHostAlloc(addr p, csize_t(n * sizeof(T))), "pinned host allocation")
    result.p = cast[ptr UncheckedArray[T]](p)

proc free*[T](x: var HostArray[T]) =
  if x.p != nil: check(pfHostFree(x.p), "pinned host free")
  x.p = nil
  x.n = 0

# ----------------------------------------------------------------------------- IPC memory handles

type IpcHandle* = array[64, uint8]

proc ipcHandle*[T](x: DevArray[T]): IpcHandle =
  ## Handle through which another process on the node can map x's allocation.
  doAssert pfIpcHandleBytes() == sizeof(IpcHandle)
  check(pfIpcGet(addr result, x.p), "IPC handle")

proc ipcOpen*[T](h: IpcHandle, n: int, ok: var bool): DevArray[T] =
  ## Maps another process's allocation (n elements); ok = false if the runtime refuses.
  var p: pointer
  var hh = h
  ok = pfIpcOpen(addr p, addr hh) == 0
  if ok:
    result.p = cast[ptr UncheckedArray[T]](p)
    result.n = n
  else:
    discard pfLastError()  # clear the sticky error

proc ipcClose*[T](x: var DevArray[T]) =
  if x.p != nil: check(pfIpcClose(x.p), "IPC close")
  x.p = nil
  x.n = 0

# ----------------------------------------------------------------------------- kernels

const devBlock* {.intdefine.} = 128   ## threads per block for devFor kernels

gpuBlockSizeRequest = devBlock

template devFor*(n: int, i: untyped, body: untyped) =
  ## Runs body for i in 0 ..< n on the GPU, one thread per i. Asynchronous: the launch returns at
  ## once; kernels, copies and reductions run in program order on the default stream.
  block:
    let devN {.inject.} = n
    if devN > 0:
      let devFin {.used.} = onGpuNowait(devN):
        let i = int(getBlockDim().x) * int(getBlockIdx().x) + int(getThreadIdx().x)
        if i < devN:
          body
      when defined(devCheck):  # debug builds (-d:devCheck): launch errors, then execution errors
        check(pfLastError(), "kernel launch")
        devSync()

# ----------------------------------------------------------------------------- reductions

var
  sumTemp: pointer = nil
  sumTempBytes: csize_t = 0
  sumOut = DevArray[float64]()
  sumOffsets = DevArray[cint]()
  sumShape = (-1, -1)

proc segmentSums*(x: DevArray[float64], start, nseg, len: int): seq[float64] =
  ## Sums of x[start + s*len ..< start + (s+1)*len] for s < nseg, on this rank's GPU.
  result = newSeq[float64](nseg)
  if nseg == 0: return
  doAssert start + nseg * len <= x.n
  if nseg * len > high(int32):
    qexError "segmentSums: " & $nseg & " segments of " & $len & " exceed 32-bit offsets"
  if sumShape != (nseg, len):
    if nseg + 1 > sumOffsets.n:
      sumOffsets.free
      sumOffsets = newDevArray[cint](nseg + 1)
      sumOut.free
      sumOut = newDevArray[float64](nseg)
    var off = newSeq[cint](nseg + 1)
    for s in 0..nseg: off[s] = cint(s * len)
    sumOffsets.toDevice off
    sumShape = (nseg, len)
  let inp = addr x.p[start]
  var need: csize_t = 0
  check(pfSegSum(nil, addr need, inp, sumOut.p, nseg.cint, sumOffsets.p), "segmented sum (size)")
  if need > sumTempBytes:
    if sumTemp != nil: check(pfFree(sumTemp), "device free")
    check(pfMalloc(addr sumTemp, need), "device allocation (reduction workspace)")
    sumTempBytes = need
  var tb = sumTempBytes
  check(pfSegSum(sumTemp, addr tb, inp, sumOut.p, nseg.cint, sumOffsets.p), "segmented sum")
  var r = newSeq[float64](sumOut.n)
  r.toHost sumOut
  for s in 0..<nseg: result[s] = r[s]
