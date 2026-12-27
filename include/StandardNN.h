#pragma once

#include "Activation.h"
#include "LayerData.h"

#include <cstddef>
#include <cstdint>
#include <random>
#include <span>
#include <string>
#include <vector>

class StandardNN
{
public:
    struct Config
    {
        std::size_t inputSize = 0;
        // Each hidden layer has one width and one activation at the same index.
        std::vector<std::size_t> neurons;
        std::vector<std::string> activations;
        int classifications = 0;
        std::string finalActivation = "softmax";
        std::uint32_t seed = 42;
        // Optional per-hidden-layer dropout rates. The classifier output never drops units.
        std::vector<float> dropout;
    };

    static constexpr std::size_t lettersHiddenWidth = 256;
    [[nodiscard]] static Config lettersConfig(std::size_t inputSize,
                                              std::size_t hiddenWidth = lettersHiddenWidth,
                                              int classifications = 26);

    explicit StandardNN(const Config& config);

    struct LayerInfo
    {
        std::size_t inputSize;
        std::size_t outputSize;
        Activation activation;
        // Row-major: weights[neuron * inputSize + input].
        std::span<const float> weights;
        std::span<const float> biases;
        float dropout;

        // Accumulate parameter gradients from dLoss/dPreActivation and return dLoss/dInput.
        [[nodiscard]] std::vector<float> backward(std::span<const float> input,
                                                   std::span<const float> delta,
                                                   LayerGradients& gradients) const;
    };

    struct ForwardCache
    {
        std::vector<float> input;
        std::vector<ActivationCache> layers;

        // A layer's input is either the original input or the preceding layer's output.
        [[nodiscard]] std::span<const float> layerInput(std::size_t index) const;
        [[nodiscard]] std::span<const float> output() const noexcept;
    };

    [[nodiscard]] std::vector<float> forward(std::span<const float> input) const;
    [[nodiscard]] ForwardCache forwardWithCache(std::span<const float> input) const;
    [[nodiscard]] ForwardCache forwardTraining(std::span<const float> input, std::mt19937& rng) const;
    [[nodiscard]] std::size_t inputSize() const noexcept;
    [[nodiscard]] std::size_t outputSize() const noexcept;
    [[nodiscard]] std::size_t layerCount() const noexcept { return layers_.size(); }
    [[nodiscard]] LayerInfo layer(std::size_t index) const;
    [[nodiscard]] LayerParameters parameters(std::size_t index);

private:
    struct Layer
    {
        Layer(std::size_t inputs, std::size_t neurons, Activation activation, float dropout, std::mt19937& rng);
        std::vector<float> forward(std::span<const float> input, std::vector<float>* preActivations) const;

        std::size_t inputSize;
        Activation activation;
        float dropout;
        // Weights are stored in consecutive rows, one row per neuron.
        std::vector<float> weights;
        std::vector<float> biases;
    };

    void validateInput(std::span<const float> input) const;
    [[nodiscard]] ForwardCache forwardCached(std::span<const float> input, std::mt19937* rng) const;
    std::vector<Layer> layers_;
};
