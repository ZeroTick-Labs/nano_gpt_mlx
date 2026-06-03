#include <metal_stdlib>
using namespace metal;

// Quantum superposition: |ψ⟩ = α|a⟩ + β|b⟩
// Each thread handles one amplitude in the state vector
kernel void superposition(
    device const float* state_a [[ buffer(0) ]],
    device const float* state_b [[ buffer(1) ]],
    device       float* out     [[ buffer(2) ]],
    constant     float& alpha   [[ buffer(3) ]],
    constant     float& beta    [[ buffer(4) ]],
    uint index [[ thread_position_in_grid ]]
) {
    out[index] = alpha * state_a[index] + beta * state_b[index];
}
