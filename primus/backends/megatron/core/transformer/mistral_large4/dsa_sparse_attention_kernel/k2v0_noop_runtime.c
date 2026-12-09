/*
 * Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
 *
 * See LICENSE for license information.
 */
/* K2 v0, written new: a NO-OP runtime library for the BUILD only. The compiler's own launch library binds these
   28 runtime symbols when it is loaded (FlyDSL 0.5; BUILD.sh checks the list against that library); in the
   compile-only mode nothing is launched, but without them the build's process ends with a non-zero status. Every
   function returns 0 and does nothing. Never shipped with the kernels. */
int hipDeviceSynchronize(void) { return 0; }
int hipEventCreateWithFlags(void) { return 0; }
int hipEventDestroy(void) { return 0; }
int hipEventRecord(void) { return 0; }
int hipEventSynchronize(void) { return 0; }
int hipFree(void) { return 0; }
int hipGetDevice(void) { return 0; }
int hipGetErrorName(void) { return 0; }
int hipGetLastError(void) { return 0; }
int hipHostGetDevicePointer(void) { return 0; }
int hipHostRegister(void) { return 0; }
int hipHostUnregister(void) { return 0; }
int hipMalloc(void) { return 0; }
int hipMemcpy(void) { return 0; }
int hipMemcpyAsync(void) { return 0; }
int hipMemset(void) { return 0; }
int hipMemsetD16Async(void) { return 0; }
int hipMemsetD32Async(void) { return 0; }
int hipModuleGetFunction(void) { return 0; }
int hipModuleLaunchKernel(void) { return 0; }
int hipModuleLoadData(void) { return 0; }
int hipModuleOccupancyMaxActiveBlocksPerMultiprocessor(void) { return 0; }
int hipModuleUnload(void) { return 0; }
int hipSetDevice(void) { return 0; }
int hipStreamCreate(void) { return 0; }
int hipStreamDestroy(void) { return 0; }
int hipStreamSynchronize(void) { return 0; }
int hipStreamWaitEvent(void) { return 0; }
