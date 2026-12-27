#pragma once

#include <span>
#include <vector>

// Writable views into the network. A caller can change values but cannot resize a layer.
struct LayerParameters
{
    std::span<float> weights;
    std::span<float> biases;
    std::span<float> scales{}; // Batch normalization gamma, when enabled.
};

// Same layout as LayerParameters, with separate storage for batch accumulation.
struct LayerGradients
{
    std::vector<float> weights;
    std::vector<float> biases;
    std::vector<float> scales;
};

struct ActivationCache
{
    std::vector<float> preActivations;
    std::vector<float> activations;
    std::vector<float> dropoutMask;
    std::vector<float> dropped;

    [[nodiscard]] std::span<const float> output() const noexcept
    {
        return dropped.empty() ? activations : dropped;
    }
};
