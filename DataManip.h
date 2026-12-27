#pragma once

#include <cstddef>
#include <filesystem>
#include <iosfwd>
#include <random>
#include <vector>

struct DataSplit;

class DataManip
{
public:
    static constexpr std::size_t side = 28;
    static constexpr std::size_t pixelsPerImage = side * side;
    using Examples = std::vector<std::vector<float>>;

    DataManip(const std::filesystem::path& imagePath, std::size_t exampleCount);

    // EMNIST Letters uses file labels 1 through 26. Other splits can specify their range.
    DataManip(const std::filesystem::path& imagePath, const std::filesystem::path& labelPath,
              std::size_t exampleCount, int classCount = 26, int labelOffset = 1);

    // File streams close when loading finishes. The vectors own the remaining data.
    ~DataManip() = default;

    // Keep both copying and moving available for the two split overloads.
    DataManip(const DataManip&) = default;
    DataManip& operator=(const DataManip&) = default;
    DataManip(DataManip&&) noexcept = default;
    DataManip& operator=(DataManip&&) noexcept = default;

    // Each row is one upright image, flattened in row-major order.
    const Examples& examples() const noexcept { return examples_; }

    // Zero-based targets in the same order as examples(), empty for image-only loads.
    const std::vector<int>& labels() const noexcept { return labels_; }
    void shuffle(std::mt19937& rng);

    // Split in the current order. Pass an rvalue to transfer the rows without copying pixels.
    DataSplit split(double trainingFraction, double validationFraction) const &;
    DataSplit split(double trainingFraction, double validationFraction) &&;

private:
    DataManip() = default;
    void loadImages(std::ifstream& file, std::size_t exampleCount);
    DataSplit partition(std::size_t trainingCount);

    Examples examples_;
    std::vector<int> labels_;
};

struct DataSplit
{
    DataManip training;
    DataManip validation;
};
