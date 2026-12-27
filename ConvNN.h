#pragma once

#include "Activation.h"
#include "LayerData.h"

#include <cstddef>
#include <cstdint>
#include <random>
#include <span>
#include <string>
#include <vector>

class ConvNN
{
public:
    static constexpr std::size_t kernelSide = 3;
    static constexpr std::size_t kernelArea = kernelSide * kernelSide;
    static constexpr float normalizationEpsilon = 1e-5f;

    struct BlockConfig
    {
        std::size_t filters = 0;
        std::size_t poolSize = 2; // Zero keeps the full spatial resolution.
        std::string activation = "relu";
        bool batchNorm = false;
        float spatialDropout = 0.0f;
    };

    struct Config
    {
        std::vector<BlockConfig> blocks;
        std::uint32_t seed = 42;
    };

    [[nodiscard]] static Config lettersConfig();

    // Convolution -> optional batch norm -> activation -> spatial dropout -> optional pooling.
    explicit ConvNN(const Config& config);
    explicit ConvNN(std::size_t blockCount, std::uint32_t seed = 42);
    explicit ConvNN(const std::vector<BlockConfig>& blocks, std::uint32_t seed = 42);

    struct BlockCache
    {
        ActivationCache convolution;
        std::vector<float> normalized; // Before the learnable scale and shift.
        std::vector<float> pooled;
        // Each index points into convolution.output(), including the channel offset.
        std::vector<std::size_t> poolIndices;

        [[nodiscard]] std::span<const float> output() const noexcept
        {
            return pooled.empty() ? convolution.output() : pooled;
        }
    };

    struct BlockInfo
    {
        std::size_t inputChannels;
        std::size_t outputChannels;
        std::size_t inputSide;
        std::size_t outputSide;
        std::size_t poolSize;
        Activation activation;
        // Filter, input channel, kernel row, kernel column.
        std::span<const float> weights;
        std::span<const float> biases; // Batch norm shift (beta) when normalization is enabled.
        std::span<const float> scales; // Batch norm scale (gamma), empty otherwise.
        std::span<const float> runningMean;
        std::span<const float> runningVariance;
        float spatialDropout;

        [[nodiscard]] std::span<const float, kernelArea> kernel(std::size_t filter, std::size_t channel) const;
        // Single-example backward pass using inference statistics.
        [[nodiscard]] std::vector<float> backward(std::span<const float> input, const BlockCache& cache,
                                                   std::span<const float> pooledGradient,
                                                   LayerGradients& gradients) const;
        [[nodiscard]] std::vector<float> activationGradient(const BlockCache& cache,
                                                            std::span<const float> outputGradient) const;
        [[nodiscard]] std::vector<float> kernelBackward(std::span<const float> input,
                                                       std::span<const float> delta,
                                                       LayerGradients& gradients) const;
    };

    struct ForwardCache
    {
        std::vector<float> input;
        std::vector<BlockCache> blocks;

        [[nodiscard]] std::span<const float> blockInput(std::size_t index) const;
        [[nodiscard]] std::span<const float> output() const noexcept;
    };

    struct BatchStatistics
    {
        std::vector<float> mean;
        std::vector<float> variance;
    };

    struct BatchCache
    {
        std::vector<ForwardCache> samples;
        std::vector<BatchStatistics> statistics;
    };

    // One upright EMNIST image in, one flat vector in channel, row, column order out.
    [[nodiscard]] std::vector<float> forward(std::span<const float> image) const;
    [[nodiscard]] ForwardCache forwardWithCache(std::span<const float> image) const;
    [[nodiscard]] BatchCache forwardTraining(std::span<const std::vector<float>> images, std::mt19937& rng) const;
    void backwardTraining(const BatchCache& cache, std::span<std::vector<float>> deltas,
                          std::span<LayerGradients> gradients) const;
    void updateRunningStatistics(std::span<const BatchStatistics> statistics);
    // Restore inference statistics exactly, without applying the training momentum.
    void restoreRunningStatistics(std::size_t index, BatchStatistics statistics);
    [[nodiscard]] std::size_t outputSize() const noexcept;
    [[nodiscard]] std::size_t blockCount() const noexcept { return blocks_.size(); }
    [[nodiscard]] BlockInfo block(std::size_t index) const;
    [[nodiscard]] LayerParameters parameters(std::size_t index);

private:
    struct Block
    {
        Block(std::size_t inputChannels, std::size_t inputSide, const BlockConfig& config, std::mt19937& rng);

        std::size_t outputSide() const noexcept;
        std::vector<float> convolve(std::span<const float> input) const;
        void normalize(std::span<float> values, std::span<const float> mean, std::span<const float> variance,
                       std::vector<float>* normalized) const;
        void normalizeBatch(BatchCache& batch, std::size_t index) const;
        void activate(BlockCache& cache, std::mt19937* rng) const;
        std::vector<float> maxPool(std::span<const float> activated, std::vector<std::size_t>* poolIndices) const;

        std::size_t inputChannels;
        std::size_t inputSide;
        std::size_t poolSize;
        Activation activation;
        float spatialDropout;
        // One 3 x 3 kernel per output filter and input channel.
        std::vector<float> weights;
        std::vector<float> biases;
        std::vector<float> scales;
        std::vector<float> runningMean;
        std::vector<float> runningVariance;
    };

    static void validateInput(std::span<const float> image);
    std::vector<Block> blocks_;
};
