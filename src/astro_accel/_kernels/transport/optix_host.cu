// One pipeline per shared library. OptiX owns acceleration structure layout.
#include <cstdio>
#include <cstring>
#include <cuda_runtime.h>
#include <optix.h>
#include <optix_function_table_definition.h>
#include <optix_stubs.h>
// OptiX stack utilities call the inline stubs above.
#include <optix_stack_size.h>
static OptixDeviceContext ctx;
static OptixPipeline pipeRT;
static OptixModule mod;
static OptixProgramGroup pg[3];
static OptixShaderBindingTable sbt;
static CUdeviceptr gas, scratch;
static size_t gasSize, scratchSize;
#define CHECK(x)                                                               \
  do {                                                                         \
    auto err = (x);                                                            \
    if (err) {                                                                 \
      fprintf(stderr, "line %d: %s (%d)\n", __LINE__, #x, int(err));           \
      return int(err);                                                         \
    }                                                                          \
  } while (0)
static void callback(unsigned lvl, const char *tag, const char *message,
                     void *) {
  fprintf(stderr, "OptiX %d %s %s\n", lvl, tag, message);
}
extern "C" int setup(const char *ptx) {
  CHECK(cudaFree(nullptr));
  CHECK(optixInit());
  OptixDeviceContextOptions opt = {};
  opt.logCallbackFunction = callback;
  opt.logCallbackLevel = 2;
  CHECK(optixDeviceContextCreate(nullptr, &opt, &ctx));
  OptixModuleCompileOptions m = {};
  OptixPipelineCompileOptions p = {};
  p.traversableGraphFlags = OPTIX_TRAVERSABLE_GRAPH_FLAG_ALLOW_SINGLE_GAS;
  p.numPayloadValues = 2;
  p.numAttributeValues = 2;
  p.pipelineLaunchParamsVariableName = "params";
  p.usesPrimitiveTypeFlags = OPTIX_PRIMITIVE_TYPE_FLAGS_CUSTOM;
  CHECK(
      optixModuleCreate(ctx, &m, &p, ptx, strlen(ptx), nullptr, nullptr, &mod));
  OptixProgramGroupDesc d[3] = {};
  d[0].kind = OPTIX_PROGRAM_GROUP_KIND_RAYGEN;
  d[0].raygen.module = mod;
  d[0].raygen.entryFunctionName = "__raygen__main";
  d[1].kind = OPTIX_PROGRAM_GROUP_KIND_MISS;
  d[1].miss.module = mod;
  d[1].miss.entryFunctionName = "__miss__none";
  d[2].kind = OPTIX_PROGRAM_GROUP_KIND_HITGROUP;
  d[2].hitgroup.moduleIS = mod;
  d[2].hitgroup.entryFunctionNameIS = "__intersection__visit";
  OptixProgramGroupOptions oo = {};
  CHECK(optixProgramGroupCreate(ctx, d, 3, &oo, nullptr, nullptr, pg));
  OptixPipelineLinkOptions l = {};
  l.maxTraceDepth = 1;
  CHECK(optixPipelineCreate(ctx, &p, &l, pg, 3, nullptr, nullptr, &pipeRT));
  OptixStackSizes ss = {};
  constexpr int H = OPTIX_SBT_RECORD_HEADER_SIZE;
  alignas(OPTIX_SBT_RECORD_ALIGNMENT) char rec[3][H];
  for (int i = 0; i < 3; i++) {
    CHECK(optixUtilAccumulateStackSizes(pg[i], &ss, pipeRT));
    CHECK(optixSbtRecordPackHeader(pg[i], rec[i]));
  }
  unsigned a, b, c;
  CHECK(optixUtilComputeStackSizes(&ss, 1, 0, 0, &a, &b, &c));
  CHECK(optixPipelineSetStackSize(pipeRT, a, b, c, 1));
  CHECK(cudaMalloc((void **)&sbt.raygenRecord, sizeof(rec)));
  CHECK(cudaMemcpy((void *)sbt.raygenRecord, rec, sizeof(rec),
                   cudaMemcpyHostToDevice));
  sbt.missRecordBase = sbt.raygenRecord + H;
  sbt.hitgroupRecordBase = sbt.raygenRecord + 2 * H;
  sbt.missRecordCount = sbt.hitgroupRecordCount = 1;
  sbt.missRecordStrideInBytes = sbt.hitgroupRecordStrideInBytes = H;
  return 0;
}
static int reserve(CUdeviceptr &p, size_t &cap, size_t n) {
  if (cap < n) {
    if (p)
      CHECK(cudaFree((void *)p));
    cap = p = 0;
    CHECK(cudaMalloc((void **)&p, n));
    cap = n;
  }
  return 0;
}
extern "C" int build(CUdeviceptr boxes, int n, OptixTraversableHandle *handle) {
  OptixBuildInput in = {};
  in.type = OPTIX_BUILD_INPUT_TYPE_CUSTOM_PRIMITIVES;
  unsigned flags = OPTIX_GEOMETRY_FLAG_REQUIRE_SINGLE_ANYHIT_CALL;
  auto &x = in.customPrimitiveArray;
  x.aabbBuffers = &boxes;
  x.numPrimitives = n;
  x.flags = &flags;
  x.numSbtRecords = 1;
  OptixAccelBuildOptions o = {};
  o.buildFlags = OPTIX_BUILD_FLAG_PREFER_FAST_TRACE;
  o.operation = OPTIX_BUILD_OPERATION_BUILD;
  OptixAccelBufferSizes sz;
  CHECK(optixAccelComputeMemoryUsage(ctx, &o, &in, 1, &sz));
  CHECK(reserve(gas, gasSize, sz.outputSizeInBytes));
  CHECK(reserve(scratch, scratchSize, sz.tempSizeInBytes));
  CHECK(optixAccelBuild(ctx, 0, &o, &in, 1, scratch, scratchSize, gas, gasSize,
                        handle, nullptr, 0));
  return 0;
}
extern "C" int launch(CUdeviceptr params, int bytes, int n) {
  CHECK(optixLaunch(pipeRT, 0, params, bytes, &sbt, n, 1, 1));
  return 0;
}
extern "C" int release() {
  CHECK(cudaDeviceSynchronize());
  CHECK(cudaFree((void *)gas));
  CHECK(cudaFree((void *)scratch));
  CHECK(cudaFree((void *)sbt.raygenRecord));
  gas = scratch = gasSize = scratchSize = 0;
  CHECK(optixPipelineDestroy(pipeRT));
  for (auto group : pg)
    CHECK(optixProgramGroupDestroy(group));
  CHECK(optixModuleDestroy(mod));
  CHECK(optixDeviceContextDestroy(ctx));
  return 0;
}
