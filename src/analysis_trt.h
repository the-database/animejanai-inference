#pragma once
#include "aji_analysis.h"

// Keep the TensorRT observer opaque to the native module. Both implement
// the same C ABI, but each DLL owns its own observer allocation.
namespace trt_observer {
decltype(aji_observer_create) create;
decltype(aji_observer_run) run;
decltype(aji_observer_destroy) destroy;
}
