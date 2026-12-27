#pragma once

#include "ConvNN.h"
#include "StandardNN.h"

#include <filesystem>
#include <optional>

// A complete EMNIST classifier. The output index plus labelOffset gives the IDX label.
struct Model
{
    std::optional<ConvNN> cnn;
    StandardNN classifier;
    int labelOffset = 1;

    [[nodiscard]] std::vector<float> predict(std::span<const float> image) const;
    void save(const std::filesystem::path& path) const;
    [[nodiscard]] static Model load(const std::filesystem::path& path);
};
