#pragma once

#include "ConvNN.h"
#include "DataManip.h"
#include "StandardNN.h"

#include <cstddef>
#include <span>
#include <vector>

class Backprop
{
public:
    enum class Loss
    {
        CrossEntropy,
        MeanSquaredError
    };

    struct Metrics
    {
        double loss = 0.0;
        double accuracy = 0.0; // Fraction of examples classified correctly.
    };

    // Rows are true classes, columns are predicted classes.
    using ConfusionMatrix = std::vector<std::vector<std::size_t>>;

    struct Gradients
    {
        Metrics metrics;
        std::vector<LayerGradients> dense;
        std::vector<LayerGradients> convolution;
        std::vector<ConvNN::BatchStatistics> statistics;
    };

    // The models must outlive the trainer. Both constructors update them in place.
    explicit Backprop(StandardNN& classifier, float learningRate = 0.01f, Loss loss = Loss::CrossEntropy,
                      std::uint32_t seed = 42);
    Backprop(ConvNN& cnn, StandardNN& classifier, float learningRate = 0.01f, Loss loss = Loss::CrossEntropy,
             std::uint32_t seed = 42);

    // Returns mean gradients without updating the models.
    [[nodiscard]] Gradients computeGradients(std::span<const std::vector<float>> examples,
                                             std::span<const int> labels) const;
    Metrics trainBatch(std::span<const std::vector<float>> examples, std::span<const int> labels);
    Metrics trainEpoch(const DataManip& data, std::size_t batchSize = 32);
    [[nodiscard]] Metrics evaluate(const DataManip& data, ConfusionMatrix* confusion = nullptr) const;

private:
    [[nodiscard]] Gradients calculate(std::span<const std::vector<float>> examples, std::span<const int> labels,
                                      std::mt19937& rng) const;
    void validateBatch(std::span<const std::vector<float>> examples, std::span<const int> labels) const;
    [[nodiscard]] Metrics score(const ActivationCache& output, int target, ConfusionMatrix* confusion = nullptr) const;
    [[nodiscard]] std::vector<float> outputGradient(const ActivationCache& output, int target) const;

    StandardNN& classifier_;
    ConvNN* cnn_ = nullptr;
    float learningRate_;
    Loss loss_;
    std::mt19937 rng_;
};
