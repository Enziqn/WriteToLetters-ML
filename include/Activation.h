#pragma once

#include "LayerData.h"

#include <random>
#include <span>
#include <string_view>

enum class Activation
{
    Relu,
    LeakyRelu,
    Gelu,
    Sigmoid,
    Tanh,
    Linear,
    Softmax
};

Activation parseActivation(std::string_view keyword, bool allowSoftmax = false);
void applyActivation(Activation activation, std::span<float> values);
void validateDropout(float rate);
// A group is one neuron for dense dropout or one whole feature map for spatial dropout.
void applyDropout(ActivationCache& cache, float rate, std::size_t groupSize, std::mt19937& rng);
// Convert dLoss/dActivation to dLoss/dPreActivation in place.
void backwardActivation(Activation activation, const ActivationCache& cache, std::span<float> gradient);
float initialWeightScale(Activation activation, float fanIn, float fanOut);
