# CUDA graphs for regular frame inference

On a non-default CUDA stream, the TensorRT backend can capture preprocessing,
the spatial model chain and postprocessing in one executable. This works with
native models, TensorRT engines and mixed chains. The first call executes and
synchronizes an eager warmup. Later calls update the captured conversion nodes
with the current device addresses and byte pitches for every input and output
plane. The caller must keep those allocations valid until the stream completes.

Those updates go through the CUDA driver API (`cuGraphKernelNodeGetParams`,
`cuGraphExecKernelNodeSetParams`), never the runtime's kernel-node calls. The runtime
names a kernel by its host stub and resolves it through cudart's registry, which
keeps entries from a backend library the dispatcher unloaded with an earlier
context. A player that makes a context per file (mpv) reloads the backend each
time, and in 0.33.0 the runtime calls soon returned a stale stub and crashed the
update. Each conversion node also keeps its own copy of its argument values;
only the plane pointers and pitches change per frame.

The graph belongs to the current chain configuration. Its key includes input
and output dimensions and formats, plus input matrix and range. Input chroma
siting is also part of the key for NV12 and P010. Planar 4:4:4 inputs reuse
the graph across siting changes because their chroma is already full resolution.
Postprocessing uses the input matrix and range and places subsampled output
chroma on the left. Callers can vary the output color tags, surfaces and pitches
while reusing the executable. Selecting a slot takes effect at the next
`aji_configure`, which invalidates the graph before replacing its dependencies.

If capture, conversion-node identification or instantiation fails, the warmup
has already produced the requested frame. The next call uses staging. If an
update fails during replay, the backend discards the executable and handles
that same frame through the fallback. Staging buffers are allocated on first
use of the fallback. The backend can run eagerly if staged capture is unavailable.
Execution errors during direct warmup or launch reach the caller.

Set `AJI_NO_GRAPH=1` before creating the backend to run eagerly; this turns
off both the updatable graph and staged capture. Graph replay stays enabled on
an eligible stream when the variable is unset, empty or only whitespace, or
set to `0`, `off`, `no` or `false` (any case; surrounding whitespace, such as
the trailing space cmd's `set AJI_NO_GRAPH=0 && ...` stores, is ignored). Any
other value, such as `1`, `yes` or `on`, runs eagerly. Default-stream
calls run eagerly. The former `AJI_DIRECT_GRAPH` opt-in is no longer needed.
The updatable graph was validated for regular spatial inference. Validation
with interleaved RIFE interpolation is still pending. RIFE-enabled chains
therefore keep staging for graphed spatial inference and receive no staging
VRAM savings. Temporal sequence entry points use their existing paths.

## Checking replay

Build `aji_trt`. The regression uses Python's standard library, a compatible CUDA
runtime and either a chain configuration with its model directory or an engine
built for the selected input dimensions. Supply a new output directory.

```text
python sanity/direct_graph.py --backend BUILD/aji_trt.dll --cuda-runtime RUNTIME/cudart64_13.dll --engine MODEL.engine --width 1920 --height 1080 --output NEW_RESULTS
python sanity/direct_graph.py --backend BUILD/aji_trt.dll --cuda-runtime RUNTIME/cudart64_13.dll --conf CONFIG --models MODEL_DIR --slot 1 --width 320 --height 180 --output OTHER_RESULTS
```

For a mixed configuration that needs to build a TensorRT engine, pass
`--trtexec PATH_TO_TRTEXEC`. Use the appropriate shared-library names on Linux.
The test compares each output plane's active bytes with eager execution in a
separate process. It rotates different pitches and addresses, queues frames
before synchronization, changes color metadata and reconfigures at the same shape.

`sanity/frame_graph_reload.py` checks graphs across backend reloads: it creates,
runs and destroys a context per size through the dispatcher (`--dispatcher
BUILD/aji.dll`, with `--cuda-runtime`, `--conf` and `--models` as above), over
4:2:0 and 4:4:4 outputs and portrait sizes, and fails unless every context
captures an updatable graph without a staged fallback.

To check failure handling, build a second test backend with
`sanity/direct_graph_faults.h` forced into the `aji_trt.cpp` translation unit
(`/FI` on MSVC, `-include` on GCC or Clang) and pass it as `--fault-backend`.
The `aji_frame_graph_test` CTest also checks metadata keys and plane binding on a CPU.

## Timing changes in chroma siting

To measure the cost of changing input metadata, run the HD Balanced slot on four
rotating 720p planar 4:4:4 frames. All three planes have full resolution, so
changing the siting tag leaves the sampled pixels alone. Both backends receive
the same frames tagged LEFT, CENTER, LEFT, CENTER.

```sh
python sanity/paired_bench.py --reference "$BASE_BACKEND" --candidate "$CANDIDATE_BACKEND" \
  --cuda-runtime "$CUDA_RUNTIME" --models "$MODEL_DIR" --case video --slot 1002 \
  --width 1280 --height 720 --input-format yuv444p16 --alternate-siting \
  --pairs 48 --batch 8 --output alternating-siting.json
```

The benchmark generates its inputs by default. To use footage, pass four tightly
packed frames with `--raw-input`. For a fixed-LEFT control, omit `--alternate-siting`
and choose another output file. Each JSON records the siting mode and the paired
wall-clock and CUDA-event times per frame.
