#include <metal_stdlib>
using namespace metal;

// Simple vector add
kernel void vec_add(
    device const float* a   [[ buffer(0) ]],
    device const float* b   [[ buffer(1) ]],
    device       float* out [[ buffer(2) ]],
    uint index [[ thread_position_in_grid ]]
) {
    out[index] = a[index] + b[index];
}

// Quantum superposition: |ψ⟩ = α|a⟩ + β|b⟩
// Each thread handles one amplitude in the state vector
kernel void quantum_superpose(
    device const float* state_a [[ buffer(0) ]],  // amplitudes of |a⟩
    device const float* state_b [[ buffer(1) ]],  // amplitudes of |b⟩
    device       float* out     [[ buffer(2) ]],  // amplitudes of |ψ⟩
    constant     float& alpha   [[ buffer(3) ]],  // weight for |a⟩
    constant     float& beta    [[ buffer(4) ]],  // weight for |b⟩
    uint index [[ thread_position_in_grid ]]
) {
    out[index] = alpha * state_a[index] + beta * state_b[index];
}
