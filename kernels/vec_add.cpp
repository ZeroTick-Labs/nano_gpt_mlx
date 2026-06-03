#define NS_PRIVATE_IMPLEMENTATION
#define MTL_PRIVATE_IMPLEMENTATION
#include <Foundation/Foundation.hpp>
#include <Metal/Metal.hpp>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <chrono>

// 20-qubit quantum system → 2^20 = 1,048,576 amplitudes per state vector
// Superposition: |ψ⟩ = α|a⟩ + β|b⟩

int main() {
    MTL::Device *device = MTL::CreateSystemDefaultDevice();
    printf("GPU: %s\n", device->name()->utf8String());

    MTL::CommandQueue *queue = device->newCommandQueue();

    // ── Load compiled kernel ─────────────────────────────────────────────────
    NS::Error *err = nullptr;
    NS::String *path = NS::String::string("kernels.metallib", NS::UTF8StringEncoding);
    MTL::Library *lib = device->newLibrary(path, &err);
    if (!lib) {
        fprintf(stderr, "Failed to load metallib: %s\n",
                err->localizedDescription()->utf8String());
        return 1;
    }

    NS::String *fn_name = NS::String::string("superposition", NS::UTF8StringEncoding);
    MTL::Function *fn = lib->newFunction(fn_name);
    if (!fn) { fprintf(stderr, "Function not found\n"); return 1; }
    MTL::ComputePipelineState *pso = device->newComputePipelineState(fn, &err);

    // ── Setup: 20-qubit state vectors ────────────────────────────────────────
    constexpr int N_QUBITS = 20;
    size_t N = 1 << N_QUBITS;  // 2^20 = 1,048,576 amplitudes
    size_t bytes = N * sizeof(float);

    printf("Qubits: %d → state vector size: %zu amplitudes (%.1f MB)\n",
           N_QUBITS, N, bytes / 1e6);

    MTL::Buffer *buf_a   = device->newBuffer(bytes, MTL::ResourceStorageModeShared);
    MTL::Buffer *buf_b   = device->newBuffer(bytes, MTL::ResourceStorageModeShared);
    MTL::Buffer *buf_out = device->newBuffer(bytes, MTL::ResourceStorageModeShared);

    float *a = static_cast<float *>(buf_a->contents());
    float *b = static_cast<float *>(buf_b->contents());

    // State |a⟩: equal superposition (like after Hadamard on all qubits)
    float amp_a = 1.0f / sqrtf(static_cast<float>(N));

    // State |b⟩: random normalized state
    float norm_b = 0.0f;
    srand(42);
    for (size_t i = 0; i < N; i++) {
        a[i] = amp_a;
        b[i] = static_cast<float>(rand()) / RAND_MAX - 0.5f;
        norm_b += b[i] * b[i];
    }
    norm_b = sqrtf(norm_b);
    for (size_t i = 0; i < N; i++) b[i] /= norm_b;

    // α² + β² = 1 → 0.6² + 0.8² = 0.36 + 0.64 = 1.0
    float alpha = 0.6f;
    float beta  = 0.8f;

    NS::UInteger tg_size = pso->maxTotalThreadsPerThreadgroup();
    if (tg_size > N) tg_size = N;
    MTL::Size threadgroup = MTL::Size::Make(tg_size, 1, 1);
    MTL::Size grid = MTL::Size::Make(N, 1, 1);

    // ── Warmup (first dispatch has extra overhead) ───────────────────────────
    {
        MTL::CommandBuffer *cmd = queue->commandBuffer();
        MTL::ComputeCommandEncoder *enc = cmd->computeCommandEncoder();
        enc->setComputePipelineState(pso);
        enc->setBuffer(buf_a, 0, 0);
        enc->setBuffer(buf_b, 0, 1);
        enc->setBuffer(buf_out, 0, 2);
        enc->setBytes(&alpha, sizeof(float), 3);
        enc->setBytes(&beta, sizeof(float), 4);
        enc->dispatchThreads(grid, threadgroup);
        enc->endEncoding();
        cmd->commit();
        cmd->waitUntilCompleted();
    }

    // ── Benchmark: 1000 dispatches ───────────────────────────────────────────
    constexpr int ITERS = 1000;
    auto t0 = std::chrono::high_resolution_clock::now();

    for (int iter = 0; iter < ITERS; iter++) {
        MTL::CommandBuffer *cmd = queue->commandBuffer();
        MTL::ComputeCommandEncoder *enc = cmd->computeCommandEncoder();
        enc->setComputePipelineState(pso);
        enc->setBuffer(buf_a, 0, 0);
        enc->setBuffer(buf_b, 0, 1);
        enc->setBuffer(buf_out, 0, 2);
        enc->setBytes(&alpha, sizeof(float), 3);
        enc->setBytes(&beta, sizeof(float), 4);
        enc->dispatchThreads(grid, threadgroup);
        enc->endEncoding();
        cmd->commit();
        cmd->waitUntilCompleted();
    }

    auto t1 = std::chrono::high_resolution_clock::now();
    double total_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    double gpu_ms = total_ms / ITERS;

    // ── Verify on CPU ────────────────────────────────────────────────────────
    float *out = static_cast<float *>(buf_out->contents());

    bool correct = true;
    for (size_t i = 0; i < N; i++) {
        float expected = alpha * a[i] + beta * b[i];
        if (fabsf(out[i] - expected) > 1e-5f) {
            printf("FAIL at %zu: got %f, expected %f\n", i, out[i], expected);
            correct = false;
            break;
        }
    }

    // Normalization check: sum |ψ[i]|² should be close to 1
    double norm_sq = 0.0;
    for (size_t i = 0; i < N; i++)
        norm_sq += static_cast<double>(out[i]) * out[i];

    printf("\n── Results ─────────────────────────────────────\n");
    printf("Superposition: |ψ⟩ = %.1f|a⟩ + %.1f|b⟩\n", alpha, beta);
    printf("Amplitudes:    %zu elements\n", N);
    printf("GPU time:      %.3f ms (avg over %d iters)\n", gpu_ms, ITERS);
    printf("Throughput:    %.1f GB/s\n",
           (3.0 * bytes) / (gpu_ms / 1000.0) / 1e9);  // 2 reads + 1 write
    printf("Correctness:   %s\n", correct ? "PASS" : "FAIL");
    printf("‖ψ‖²:          %.6f (ideal: 1.0)\n", norm_sq);
    printf("Sample ψ[0..4]: %.6f %.6f %.6f %.6f %.6f\n",
           out[0], out[1], out[2], out[3], out[4]);

    buf_out->release();
    buf_b->release();
    buf_a->release();
    pso->release();
    fn->release();
    lib->release();
    queue->release();
    device->release();
    return 0;
}
