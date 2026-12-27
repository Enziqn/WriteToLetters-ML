#include "Activation.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <numeric>
#include <numbers>
#include <stdexcept>
#include <string>

Activation parseActivation(std::string_view keyword, bool allowSoftmax)
{
    std::string name(keyword);
    for (char& c : name)
        c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));

    if (name == "relu") return Activation::Relu;
    if (name == "gelu") return Activation::Gelu;
    if (name == "leaky_relu" || name == "leakyrelu" || name == "leaky relu" || name == "leaky-relu")
        return Activation::LeakyRelu;
    if (name == "sigmoid") return Activation::Sigmoid;
    if (name == "tanh") return Activation::Tanh;
    if (name == "linear") return Activation::Linear;
    if (name == "softmax")
    {
        if (!allowSoftmax)
            throw std::invalid_argument("Softmax is only supported for the classification output.");
        return Activation::Softmax;
    }
    throw std::invalid_argument("Unknown activation: " + std::string(keyword));
}

float initialWeightScale(Activation activation, float fanIn, float fanOut)
{
    // He initialization for rectifiers, Xavier initialization for other activations.
    if (activation == Activation::Relu || activation == Activation::LeakyRelu || activation == Activation::Gelu)
        return std::sqrt(2.0f / fanIn);
    return std::sqrt(2.0f / (fanIn + fanOut));
}

void applyActivation(Activation activation, std::span<float> values)
{
    switch (activation)
    {
    case Activation::Relu:
        for (float& x : values)
            x = std::max(0.0f, x);
        break;
    case Activation::LeakyRelu:
        for (float& x : values)
            x = x < 0.0f ? 0.01f * x : x;
        break;
    case Activation::Gelu:
        for (float& x : values)
            x *= 0.5f * std::erfc(-x * std::numbers::sqrt2_v<float> / 2.0f);
        break;
    case Activation::Sigmoid:
        for (float& x : values)
        {
            const float e = std::exp(-std::abs(x));
            x = x < 0.0f ? e / (1.0f + e) : 1.0f / (1.0f + e);
        }
        break;
    case Activation::Tanh:
        for (float& x : values)
            x = std::tanh(x);
        break;
    case Activation::Linear:
        break;
    case Activation::Softmax:
    {
        if (values.empty())
            throw std::invalid_argument("Softmax requires at least one score.");
        // Subtracting the largest logit keeps every exponential at most 1.
        const float largest = *std::max_element(values.begin(), values.end());
        double total = 0.0;
        for (float& x : values)
        {
            x = std::exp(x - largest);
            total += x;
        }
        for (float& x : values)
            x = static_cast<float>(x / total);
        break;
    }
    }
}

void validateDropout(float rate)
{
    if (!std::isfinite(rate) || rate < 0.0f || rate >= 1.0f)
        throw std::invalid_argument("Dropout must be in the range [0, 1).");
}

void applyDropout(ActivationCache& cache, float rate, std::size_t groupSize, std::mt19937& rng)
{
    if (rate == 0.0f)
        return;
    validateDropout(rate);
    if (groupSize == 0 || cache.activations.size() % groupSize != 0)
        throw std::invalid_argument("Invalid dropout group size.");

    std::bernoulli_distribution keep(1.0 - rate);
    const float scale = 1.0f / (1.0f - rate);
    cache.dropoutMask.resize(cache.activations.size() / groupSize);
    cache.dropped.resize(cache.activations.size());
    for (std::size_t group = 0; group < cache.dropoutMask.size(); ++group)
    {
        const float mask = keep(rng) ? scale : 0.0f;
        cache.dropoutMask[group] = mask;
        const auto start = group * groupSize;
        for (std::size_t i = start; i < start + groupSize; ++i)
            cache.dropped[i] = cache.activations[i] * mask;
    }
}

void backwardActivation(Activation activation, const ActivationCache& cache, std::span<float> gradient)
{
    if (gradient.size() != cache.preActivations.size() || gradient.size() != cache.activations.size())
        throw std::invalid_argument("Activation gradient has the wrong size.");

    if (!cache.dropoutMask.empty())
    {
        if (gradient.size() % cache.dropoutMask.size() != 0)
            throw std::invalid_argument("Dropout mask does not match the activation size.");
        const auto groupSize = gradient.size() / cache.dropoutMask.size();
        for (std::size_t i = 0; i < gradient.size(); ++i)
            gradient[i] *= cache.dropoutMask[i / groupSize];
    }

    switch (activation)
    {
    case Activation::Relu:
        for (std::size_t i = 0; i < gradient.size(); ++i)
            if (cache.preActivations[i] <= 0.0f)
                gradient[i] = 0.0f;
        break;
    case Activation::LeakyRelu:
        for (std::size_t i = 0; i < gradient.size(); ++i)
            if (cache.preActivations[i] < 0.0f)
                gradient[i] *= 0.01f;
        break;
    case Activation::Gelu:
        for (std::size_t i = 0; i < gradient.size(); ++i)
        {
            const float x = cache.preActivations[i];
            const float cdf = 0.5f * std::erfc(-x * std::numbers::sqrt2_v<float> / 2.0f);
            const float density = std::exp(-0.5f * x * x) / std::sqrt(2.0f * std::numbers::pi_v<float>);
            gradient[i] *= cdf + x * density;
        }
        break;
    case Activation::Sigmoid:
        for (std::size_t i = 0; i < gradient.size(); ++i)
            gradient[i] *= cache.activations[i] * (1.0f - cache.activations[i]);
        break;
    case Activation::Tanh:
        for (std::size_t i = 0; i < gradient.size(); ++i)
            gradient[i] *= 1.0f - cache.activations[i] * cache.activations[i];
        break;
    case Activation::Linear:
        break;
    case Activation::Softmax:
    {
        // Softmax couples all outputs. Multiply by its Jacobian without constructing it.
        const float dot = std::inner_product(gradient.begin(), gradient.end(), cache.activations.begin(), 0.0f);
        for (std::size_t i = 0; i < gradient.size(); ++i)
            gradient[i] = cache.activations[i] * (gradient[i] - dot);
        break;
    }
    }
}
