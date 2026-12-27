#include "ConvNN.h"
#include "DataManip.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace
{
    std::vector<ConvNN::BlockConfig> defaultBlocks(std::size_t count)
    {
        std::vector<ConvNN::BlockConfig> blocks;
        std::size_t side = DataManip::side;
        std::size_t filters = 8;
        for (std::size_t i = 0; i < count; ++i)
        {
            if (side < 2)
                throw std::invalid_argument("Too many pooling layers for a 28 x 28 image.");
            blocks.push_back({filters, 2});
            side = (side + 1) / 2;
            filters *= 2;
        }
        return blocks;
    }
}

ConvNN::Config ConvNN::lettersConfig()
{
    return Config{.blocks = {
        // Filters, pooling window, activation, batch norm, spatial dropout.
        {32, 0, "gelu", true},
        {32, 0, "gelu", true},
        {32, 2, "gelu", true},
        {64, 0, "gelu", true},
        {64, 2, "gelu", true, 0.10f},
        {128, 0, "gelu", true},
        {128, 0, "gelu", true, 0.15f}
    }};
}

ConvNN::ConvNN(std::size_t blockCount, std::uint32_t seed)
    : ConvNN(Config{defaultBlocks(blockCount), seed})
{
}

ConvNN::ConvNN(const std::vector<BlockConfig>& blocks, std::uint32_t seed)
    : ConvNN(Config{blocks, seed})
{
}

ConvNN::ConvNN(const Config& config)
{
    if (config.blocks.empty())
        throw std::invalid_argument("ConvNN needs at least one convolution.");

    std::mt19937 rng(config.seed);
    std::size_t channels = 1;
    std::size_t side = DataManip::side;
    blocks_.reserve(config.blocks.size());
    for (const auto& block : config.blocks)
    {
        blocks_.emplace_back(channels, side, block, rng);
        channels = block.filters;
        side = blocks_.back().outputSide();
    }
}

ConvNN::Block::Block(std::size_t channels, std::size_t side, const BlockConfig& config, std::mt19937& rng)
    : inputChannels(channels), inputSide(side), poolSize(config.poolSize),
      activation(parseActivation(config.activation)), spatialDropout(config.spatialDropout)
{
    validateDropout(spatialDropout);
    if (config.filters == 0)
        throw std::invalid_argument("Each convolution needs at least one filter.");
    if (poolSize == 1 || poolSize > inputSide)
        throw std::invalid_argument("Use zero for no pooling, or a size from 2 to the current image width.");
    if (config.filters > weights.max_size() / kernelArea / inputChannels ||
        config.filters > biases.max_size() / (inputSide * inputSide))
        throw std::length_error("Too many convolution filters.");

    biases.resize(config.filters, 0.0f);
    if (config.batchNorm)
    {
        scales.resize(config.filters, 1.0f);
        runningMean.resize(config.filters, 0.0f);
        runningVariance.resize(config.filters, 1.0f);
    }
    weights.resize(config.filters * inputChannels * kernelArea);
    const float fanIn = static_cast<float>(kernelArea * inputChannels);
    const float fanOut = static_cast<float>(kernelArea * config.filters);
    std::normal_distribution<float> weight(0.0f, initialWeightScale(activation, fanIn, fanOut));
    for (float& value : weights)
        value = weight(rng);
}

std::size_t ConvNN::Block::outputSide() const noexcept
{
    if (poolSize == 0)
        return inputSide;
    // Include a partial window along the bottom and right edges.
    return (inputSide + poolSize - 1) / poolSize;
}

std::size_t ConvNN::outputSize() const noexcept
{
    const auto& last = blocks_.back();
    return last.biases.size() * last.outputSide() * last.outputSide();
}

ConvNN::BlockInfo ConvNN::block(std::size_t index) const
{
    const auto& block = blocks_.at(index);
    return {block.inputChannels, block.biases.size(), block.inputSide, block.outputSide(),
            block.poolSize, block.activation, block.weights, block.biases, block.scales,
            block.runningMean, block.runningVariance, block.spatialDropout};
}

std::span<const float, ConvNN::kernelArea> ConvNN::BlockInfo::kernel(std::size_t filter,
                                                                    std::size_t channel) const
{
    if (filter >= outputChannels || channel >= inputChannels)
        throw std::out_of_range("Invalid convolution filter or input channel.");
    const auto offset = (filter * inputChannels + channel) * kernelArea;
    return weights.subspan(offset).first<kernelArea>();
}

LayerParameters ConvNN::parameters(std::size_t index)
{
    auto& block = blocks_.at(index);
    return {block.weights, block.biases, block.scales};
}

std::vector<float> ConvNN::BlockInfo::backward(std::span<const float> input, const BlockCache& cache,
                                               std::span<const float> pooledGradient,
                                               LayerGradients& gradients) const
{
    auto delta = activationGradient(cache, pooledGradient);
    if (!scales.empty())
    {
        if (cache.normalized.size() != delta.size() || gradients.scales.size() != outputChannels ||
            gradients.biases.size() != outputChannels)
            throw std::invalid_argument("Batch normalization gradient dimensions do not match.");
        const std::size_t area = inputSide * inputSide;
        for (std::size_t f = 0; f < outputChannels; ++f)
        {
            const float factor = scales[f] / std::sqrt(runningVariance[f] + normalizationEpsilon);
            for (std::size_t i = f * area; i < (f + 1) * area; ++i)
            {
                gradients.biases[f] += delta[i];
                gradients.scales[f] += delta[i] * cache.normalized[i];
                delta[i] *= factor;
            }
        }
    }
    return kernelBackward(input, delta, gradients);
}

std::vector<float> ConvNN::BlockInfo::activationGradient(const BlockCache& cache,
                                                        std::span<const float> outputGradient) const
{
    const auto outputSize = outputChannels * outputSide * outputSide;
    if (outputGradient.size() != outputSize || (poolSize && cache.poolIndices.size() != outputSize))
        throw std::invalid_argument("Convolution output gradient dimensions do not match.");

    std::vector<float> delta(outputChannels * inputSide * inputSide, 0.0f);
    if (poolSize)
    {
        for (std::size_t i = 0; i < outputSize; ++i)
            delta.at(cache.poolIndices[i]) += outputGradient[i];
    }
    else
        std::copy(outputGradient.begin(), outputGradient.end(), delta.begin());

    backwardActivation(activation, cache.convolution, delta);
    return delta;
}

std::vector<float> ConvNN::BlockInfo::kernelBackward(std::span<const float> input,
                                                     std::span<const float> delta,
                                                     LayerGradients& gradients) const
{
    const std::size_t area = inputSide * inputSide;
    if (input.size() != inputChannels * area || delta.size() != outputChannels * area ||
        gradients.weights.size() != weights.size() || gradients.biases.size() != outputChannels)
        throw std::invalid_argument("Convolution gradient dimensions do not match.");

    std::vector<float> inputGradient(input.size(), 0.0f);
    // Skip the zero padding. The kernel coordinates match the forward cross-correlation.
    for (std::size_t filter = 0; filter < outputChannels; ++filter)
    {
        for (std::size_t row = 0; row < inputSide; ++row)
        {
            for (std::size_t col = 0; col < inputSide; ++col)
            {
                const float error = delta[filter * area + row * inputSide + col];
                if (error == 0.0f)
                    continue;
                if (scales.empty())
                    gradients.biases[filter] += error;
                for (std::size_t channel = 0; channel < inputChannels; ++channel)
                {
                    const std::size_t kernelOffset = (filter * inputChannels + channel) * kernelArea;
                    for (std::size_t y = 0; y < kernelSide; ++y)
                    {
                        if (row + y == 0 || row + y > inputSide)
                            continue;
                        for (std::size_t x = 0; x < kernelSide; ++x)
                        {
                            if (col + x == 0 || col + x > inputSide)
                                continue;
                            const auto pixel = channel * area + (row + y - 1) * inputSide + col + x - 1;
                            const auto weight = kernelOffset + y * kernelSide + x;
                            gradients.weights[weight] += error * input[pixel];
                            inputGradient[pixel] += weights[weight] * error;
                        }
                    }
                }
            }
        }
    }
    return inputGradient;
}

std::span<const float> ConvNN::ForwardCache::blockInput(std::size_t index) const
{
    if (index >= blocks.size())
        throw std::out_of_range("Invalid convolution block index.");
    if (index == 0)
        return input;
    return blocks[index - 1].output();
}

std::span<const float> ConvNN::ForwardCache::output() const noexcept
{
    if (blocks.empty())
        return {};
    return blocks.back().output();
}

void ConvNN::validateInput(std::span<const float> image)
{
    if (image.size() != DataManip::pixelsPerImage)
        throw std::invalid_argument("ConvNN expects one 28 x 28 image (784 pixels).");
}

std::vector<float> ConvNN::forward(std::span<const float> image) const
{
    validateInput(image);
    std::vector<float> features;
    for (const auto& block : blocks_)
    {
        features = block.convolve(image);
        block.normalize(features, block.runningMean, block.runningVariance, nullptr);
        applyActivation(block.activation, features);
        if (block.poolSize)
            features = block.maxPool(features, nullptr);
        image = features;
    }
    return features;
}

ConvNN::ForwardCache ConvNN::forwardWithCache(std::span<const float> image) const
{
    validateInput(image);
    ForwardCache cache;
    cache.input.assign(image.begin(), image.end());
    cache.blocks.reserve(blocks_.size());
    for (const auto& block : blocks_)
    {
        auto& values = cache.blocks.emplace_back();
        values.convolution.preActivations = block.convolve(image);
        block.normalize(values.convolution.preActivations, block.runningMean, block.runningVariance,
                        &values.normalized);
        block.activate(values, nullptr);
        image = values.output();
    }
    return cache;
}

void ConvNN::Block::activate(BlockCache& cache, std::mt19937* rng) const
{
    auto& conv = cache.convolution;
    conv.activations = conv.preActivations;
    applyActivation(activation, conv.activations);
    if (rng)
        applyDropout(conv, spatialDropout, inputSide * inputSide, *rng);
    if (poolSize)
        cache.pooled = maxPool(conv.output(), &cache.poolIndices);
}

std::vector<float> ConvNN::Block::convolve(std::span<const float> input) const
{
    const std::size_t area = inputSide * inputSide;
    const std::size_t paddedSide = inputSide + kernelSide - 1;
    const std::size_t paddedArea = paddedSide * paddedSide;
    std::vector<float> padded(inputChannels * paddedArea, 0.0f);
    for (std::size_t channel = 0; channel < inputChannels; ++channel)
    {
        for (std::size_t row = 0; row < inputSide; ++row)
        {
            const auto* source = input.data() + channel * area + row * inputSide;
            auto* destination = padded.data() + channel * paddedArea + (row + 1) * paddedSide + 1;
            std::copy_n(source, inputSide, destination);
        }
    }

    std::vector<float> output(biases.size() * area);
    for (std::size_t filter = 0; filter < biases.size(); ++filter)
    {
        // With batch norm the bias is the shift after normalization, not a convolution offset.
        auto* map = output.data() + filter * area;
        std::fill_n(map, area, scales.empty() ? biases[filter] : 0.0f);
        for (std::size_t channel = 0; channel < inputChannels; ++channel)
        {
            const auto* kernel = weights.data() + (filter * inputChannels + channel) * kernelArea;
            const auto* source = padded.data() + channel * paddedArea;
            for (std::size_t row = 0; row < inputSide; ++row)
            {
                auto* target = map + row * inputSide;
                for (std::size_t y = 0; y < kernelSide; ++y)
                {
                    const auto* patch = source + (row + y) * paddedSide;
                    for (std::size_t x = 0; x < kernelSide; ++x)
                    {
                        const float weight = kernel[y * kernelSide + x];
                        for (std::size_t col = 0; col < inputSide; ++col)
                            target[col] += weight * patch[col + x];
                    }
                }
            }
        }
    }
    return output;
}

std::vector<float> ConvNN::Block::maxPool(std::span<const float> activated,
                                         std::vector<std::size_t>* poolIndices) const
{
    const std::size_t side = outputSide();
    std::vector<float> pooled(biases.size() * side * side);
    if (poolIndices)
        poolIndices->resize(pooled.size());

    for (std::size_t filter = 0; filter < biases.size(); ++filter)
    {
        const std::size_t offset = filter * inputSide * inputSide;
        for (std::size_t row = 0; row < side; ++row)
        {
            const std::size_t top = row * poolSize;
            const std::size_t bottom = std::min(top + poolSize, inputSide);
            for (std::size_t col = 0; col < side; ++col)
            {
                const std::size_t left = col * poolSize;
                const std::size_t right = std::min(left + poolSize, inputSide);
                // Keep the first maximum in row-major order when values tie.
                std::size_t winner = offset + top * inputSide + left;
                for (std::size_t y = top; y < bottom; ++y)
                {
                    for (std::size_t x = left; x < right; ++x)
                    {
                        const std::size_t candidate = offset + y * inputSide + x;
                        if (activated[candidate] > activated[winner])
                            winner = candidate;
                    }
                }
                const std::size_t output = filter * side * side + row * side + col;
                pooled[output] = activated[winner];
                if (poolIndices)
                    (*poolIndices)[output] = winner;
            }
        }
    }
    return pooled;
}
