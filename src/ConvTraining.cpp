#include "ConvNN.h"

#include <cmath>
#include <stdexcept>
#include <utility>

void ConvNN::Block::normalize(std::span<float> values, std::span<const float> mean,
                              std::span<const float> variance, std::vector<float>* normalized) const
{
    if (scales.empty())
        return;
    if (normalized)
        normalized->resize(values.size());

    const std::size_t area = inputSide * inputSide;
    for (std::size_t f = 0; f < scales.size(); ++f)
    {
        const float inverseStdDev = 1.0f / std::sqrt(variance[f] + normalizationEpsilon);
        for (std::size_t i = f * area; i < (f + 1) * area; ++i)
        {
            const float standard = (values[i] - mean[f]) * inverseStdDev;
            if (normalized)
                (*normalized)[i] = standard;
            values[i] = scales[f] * standard + biases[f];
        }
    }
}

void ConvNN::Block::normalizeBatch(BatchCache& batch, std::size_t index) const
{
    if (scales.empty())
        return;

    // A filter shares its statistics across every image and spatial position.
    const std::size_t area = inputSide * inputSide;
    const auto count = batch.samples.size() * area;
    auto& stats = batch.statistics[index];
    stats.mean.resize(scales.size());
    stats.variance.resize(scales.size());
    for (std::size_t f = 0; f < scales.size(); ++f)
    {
        double sum = 0.0;
        for (const auto& sample : batch.samples)
        {
            const auto& values = sample.blocks[index].convolution.preActivations;
            for (std::size_t i = f * area; i < (f + 1) * area; ++i)
                sum += values[i];
        }
        const double mean = sum / count;
        double squared = 0.0;
        for (const auto& sample : batch.samples)
        {
            const auto& values = sample.blocks[index].convolution.preActivations;
            for (std::size_t i = f * area; i < (f + 1) * area; ++i)
            {
                const double difference = values[i] - mean;
                squared += difference * difference;
            }
        }
        stats.mean[f] = static_cast<float>(mean);
        stats.variance[f] = static_cast<float>(squared / count);
        if (!std::isfinite(stats.mean[f]) || !std::isfinite(stats.variance[f]))
            throw std::overflow_error("Non-finite batch normalization statistics.");
    }
    for (auto& sample : batch.samples)
    {
        auto& cache = sample.blocks[index];
        normalize(cache.convolution.preActivations, stats.mean, stats.variance, &cache.normalized);
    }
}

ConvNN::BatchCache ConvNN::forwardTraining(std::span<const std::vector<float>> images, std::mt19937& rng) const
{
    if (images.empty())
        throw std::invalid_argument("CNN training requires a non-empty batch.");
    BatchCache batch;
    batch.samples.resize(images.size());
    batch.statistics.resize(blocks_.size());
    for (std::size_t i = 0; i < images.size(); ++i)
    {
        validateInput(images[i]);
        batch.samples[i].input = images[i];
        batch.samples[i].blocks.resize(blocks_.size());
    }

    for (std::size_t i = 0; i < blocks_.size(); ++i)
    {
        const auto& block = blocks_[i];
        for (auto& sample : batch.samples)
            sample.blocks[i].convolution.preActivations = block.convolve(sample.blockInput(i));
        block.normalizeBatch(batch, i);
        for (auto& sample : batch.samples)
            block.activate(sample.blocks[i], &rng);
    }
    return batch;
}

namespace
{
    void backwardNormalization(const ConvNN::BlockInfo& block, const ConvNN::BatchCache& batch,
                               std::size_t index, std::span<std::vector<float>> deltas,
                               LayerGradients& gradients)
    {
        const auto& stats = batch.statistics[index];
        const std::size_t area = block.inputSide * block.inputSide;
        const auto count = batch.samples.size() * area;
        if (stats.variance.size() != block.outputChannels || gradients.scales.size() != block.outputChannels ||
            gradients.biases.size() != block.outputChannels)
            throw std::invalid_argument("Batch normalization gradient dimensions do not match.");

        for (std::size_t f = 0; f < block.outputChannels; ++f)
        {
            double shiftGradient = 0.0;
            double scaleGradient = 0.0;
            for (std::size_t n = 0; n < batch.samples.size(); ++n)
            {
                const auto& normalized = batch.samples[n].blocks[index].normalized;
                if (normalized.size() != deltas[n].size())
                    throw std::invalid_argument("Missing normalized activations.");
                for (std::size_t i = f * area; i < (f + 1) * area; ++i)
                {
                    shiftGradient += deltas[n][i];
                    scaleGradient += deltas[n][i] * normalized[i];
                }
            }
            gradients.biases[f] += static_cast<float>(shiftGradient);
            gradients.scales[f] += static_cast<float>(scaleGradient);

            // Remove the components due to the batch mean and variance before propagating.
            const double factor = block.scales[f] / std::sqrt(stats.variance[f] + ConvNN::normalizationEpsilon);
            const double meanDelta = shiftGradient / count;
            const double meanScaled = scaleGradient / count;
            for (std::size_t n = 0; n < batch.samples.size(); ++n)
            {
                const auto& normalized = batch.samples[n].blocks[index].normalized;
                for (std::size_t i = f * area; i < (f + 1) * area; ++i)
                    deltas[n][i] = static_cast<float>(factor * (deltas[n][i] - meanDelta - normalized[i] * meanScaled));
            }
        }
    }
}

void ConvNN::backwardTraining(const BatchCache& cache, std::span<std::vector<float>> deltas,
                              std::span<LayerGradients> gradients) const
{
    if (cache.samples.empty() || cache.samples.size() != deltas.size() ||
        cache.statistics.size() != blockCount() || gradients.size() != blockCount())
        throw std::invalid_argument("CNN training cache dimensions do not match.");
    for (const auto& sample : cache.samples)
        if (sample.blocks.size() != blockCount())
            throw std::invalid_argument("CNN training cache has the wrong number of blocks.");

    for (std::size_t i = blockCount(); i-- > 0;)
    {
        const auto info = block(i);
        for (std::size_t n = 0; n < deltas.size(); ++n)
            deltas[n] = info.activationGradient(cache.samples[n].blocks[i], deltas[n]);
        if (!info.scales.empty())
            backwardNormalization(info, cache, i, deltas, gradients[i]);
        for (std::size_t n = 0; n < deltas.size(); ++n)
            deltas[n] = info.kernelBackward(cache.samples[n].blockInput(i), deltas[n], gradients[i]);
    }
}

namespace
{
    void validateStatistics(const ConvNN::BatchStatistics& statistics, std::size_t count)
    {
        if (statistics.mean.size() != count || statistics.variance.size() != count)
            throw std::invalid_argument("Batch statistics do not match the filter count.");
        for (std::size_t f = 0; f < count; ++f)
            if (!std::isfinite(statistics.mean[f]) || !std::isfinite(statistics.variance[f]) ||
                statistics.variance[f] < 0.0f)
                throw std::invalid_argument("Invalid batch statistics.");
    }
}

void ConvNN::restoreRunningStatistics(std::size_t index, BatchStatistics statistics)
{
    auto& block = blocks_.at(index);
    validateStatistics(statistics, block.scales.size());
    block.runningMean = std::move(statistics.mean);
    block.runningVariance = std::move(statistics.variance);
}

void ConvNN::updateRunningStatistics(std::span<const BatchStatistics> statistics)
{
    if (statistics.size() != blocks_.size())
        throw std::invalid_argument("Batch statistics do not match the network.");
    for (std::size_t i = 0; i < blocks_.size(); ++i)
        validateStatistics(statistics[i], blocks_[i].scales.size());

    constexpr float momentum = 0.1f;
    for (std::size_t i = 0; i < blocks_.size(); ++i)
    {
        auto& block = blocks_[i];
        for (std::size_t f = 0; f < block.scales.size(); ++f)
        {
            block.runningMean[f] = std::lerp(block.runningMean[f], statistics[i].mean[f], momentum);
            block.runningVariance[f] = std::lerp(block.runningVariance[f], statistics[i].variance[f], momentum);
        }
    }
}
