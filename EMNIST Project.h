// EMNIST Project.h : Include file for standard system include files,
// or project specific include files.

#pragma once

#include "ConvNN.h"
#include "StandardNN.h"

struct ReluCnnPreset
{
    std::size_t firstFilters;
    std::size_t secondFilters;
    std::size_t hiddenWidth;

    [[nodiscard]] ConvNN::Config convolution() const
    {
        return {.blocks = {{firstFilters, 2, "relu"}, {secondFilters, 2, "relu"}}};
    }

    [[nodiscard]] StandardNN::Config classifier(std::size_t inputSize, int classifications = 26) const
    {
        return {
            .inputSize = inputSize,
            .neurons = {hiddenWidth},
            .activations = {"relu"},
            .classifications = classifications,
            .finalActivation = "softmax"
        };
    }
};

// Each 3x3 convolution uses stride 1 and padding 1, followed by ReLU and 2x2 max pooling.
// Compact feature maps: 28x28x16 -> 14x14x16 -> 14x14x32 -> 7x7x32.
inline constexpr ReluCnnPreset compactCNN{
    .firstFilters = 16,
    .secondFilters = 32,
    .hiddenWidth = 64
};
inline constexpr ReluCnnPreset wideCNN{
    .firstFilters = 32,
    .secondFilters = 64,
    .hiddenWidth = 128
};
