#include "DataManip.h"

#include <array>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <utility>

namespace
{
    std::uint32_t readHeaderField(std::ifstream& file)
    {
        std::array<unsigned char, 4> bytes{};
        if (!file.read(reinterpret_cast<char*>(bytes.data()), bytes.size()))
            throw std::runtime_error("Incomplete IDX header.");

        // IDX stores integers most significant byte first.
        std::uint32_t value = 0;
        for (unsigned char byte : bytes)
            value = (value << 8) | byte;
        return value;
    }

    std::uint32_t readImageHeader(std::ifstream& file, const std::filesystem::path& imagePath,
                                  std::size_t exampleCount)
    {
        if (!file)
            throw std::runtime_error("Cannot open image file: " + imagePath.string());

        constexpr std::uint32_t imageMagic = 0x00000803;
        if (readHeaderField(file) != imageMagic)
            throw std::runtime_error("Expected an uncompressed IDX image file (idx3-ubyte).");

        const auto available = readHeaderField(file);
        const auto rows = readHeaderField(file);
        const auto columns = readHeaderField(file);
        if (rows != DataManip::side || columns != DataManip::side)
            throw std::runtime_error("Expected 28 x 28 EMNIST images.");

        if (exampleCount > available)
            throw std::out_of_range("Requested " + std::to_string(exampleCount) +
                " images, but the file contains only " + std::to_string(available) + ".");

        constexpr std::uintmax_t headerBytes = 16;
        const auto pixelBytes = std::uintmax_t{available} * DataManip::pixelsPerImage;
        if (std::filesystem::file_size(imagePath) < headerBytes + pixelBytes)
            throw std::runtime_error("The IDX image file is truncated.");

        return available;
    }

    std::size_t trainingSize(std::size_t total, double trainingFraction, double validationFraction)
    {
        if (!std::isfinite(trainingFraction) || !std::isfinite(validationFraction) ||
            trainingFraction < 0.0 || trainingFraction > 1.0 ||
            validationFraction < 0.0 || validationFraction > 1.0 ||
            std::abs(trainingFraction + validationFraction - 1.0) > 1e-9)
        {
            throw std::invalid_argument("Training and validation fractions must be between 0 and 1 and sum to 1.");
        }

        // Round only once so every example belongs to exactly one dataset.
        return static_cast<std::size_t>(std::round(total * trainingFraction));
    }
}

DataManip::DataManip(const std::filesystem::path& imagePath, std::size_t exampleCount)
{
    std::ifstream images(imagePath, std::ios::binary);
    readImageHeader(images, imagePath, exampleCount);
    loadImages(images, exampleCount);
}

DataManip::DataManip(const std::filesystem::path& imagePath, const std::filesystem::path& labelPath,
                     std::size_t exampleCount, int classCount, int labelOffset)
{
    if (labelOffset < 0 || labelOffset > 255 || classCount <= 0 || classCount > 256 - labelOffset)
        throw std::invalid_argument("The label range must fit in one byte.");

    std::ifstream images(imagePath, std::ios::binary);
    const auto imageCount = readImageHeader(images, imagePath, exampleCount);

    std::ifstream labels(labelPath, std::ios::binary);
    if (!labels)
        throw std::runtime_error("Cannot open label file: " + labelPath.string());

    constexpr std::uint32_t labelMagic = 0x00000801;
    if (readHeaderField(labels) != labelMagic)
        throw std::runtime_error("Expected an uncompressed IDX label file (idx1-ubyte).");

    const auto labelCount = readHeaderField(labels);
    if (labelCount != imageCount)
        throw std::runtime_error("Image and label counts differ: " + std::to_string(imageCount) +
            " images and " + std::to_string(labelCount) + " labels.");

    constexpr std::uintmax_t headerBytes = 8;
    if (std::filesystem::file_size(labelPath) < headerBytes + labelCount)
        throw std::runtime_error("The IDX label file is truncated.");

    labels_.reserve(exampleCount);
    for (std::size_t i = 0; i < exampleCount; ++i)
    {
        const int raw = labels.get();
        if (raw == std::ifstream::traits_type::eof())
            throw std::runtime_error("Could not read label " + std::to_string(i) + ".");

        const int target = raw - labelOffset;
        if (target < 0 || target >= classCount)
            throw std::runtime_error("Label " + std::to_string(raw) + " at example " +
                std::to_string(i) + " is outside the expected range.");
        labels_.push_back(target);
    }

    loadImages(images, exampleCount);
}

void DataManip::loadImages(std::ifstream& file, std::size_t exampleCount)
{
    examples_.reserve(exampleCount);
    std::array<unsigned char, pixelsPerImage> pixels{};
    for (std::size_t i = 0; i < exampleCount; ++i)
    {
        if (!file.read(reinterpret_cast<char*>(pixels.data()), pixels.size()))
            throw std::runtime_error("Could not read image " + std::to_string(i) + ".");

        auto& example = examples_.emplace_back(pixelsPerImage);
        // EMNIST stores the image transposed. Correct it while normalizing.
        for (std::size_t row = 0; row < side; ++row)
        {
            for (std::size_t col = 0; col < side; ++col)
                example[row * side + col] = pixels[col * side + row] / 255.0f;
        }
    }
}

void DataManip::shuffle(std::mt19937& rng)
{
    // Fisher-Yates chooses one swap for both the image row and its target.
    for (std::size_t remaining = examples_.size(); remaining > 1; --remaining)
    {
        const std::size_t last = remaining - 1;
        const std::size_t other = std::uniform_int_distribution<std::size_t>(0, last)(rng);
        std::swap(examples_[last], examples_[other]);
        if (!labels_.empty())
            std::swap(labels_[last], labels_[other]);
    }
}

DataSplit DataManip::split(double trainingFraction, double validationFraction) const &
{
    const auto count = trainingSize(examples_.size(), trainingFraction, validationFraction);
    return DataManip(*this).partition(count);
}

DataSplit DataManip::split(double trainingFraction, double validationFraction) &&
{
    return partition(trainingSize(examples_.size(), trainingFraction, validationFraction));
}

DataSplit DataManip::partition(std::size_t trainingCount)
{
    DataManip validation;
    if (!labels_.empty())
        validation.labels_.assign(labels_.begin() + trainingCount, labels_.end());

    const auto firstValidation = examples_.begin() + trainingCount;
    validation.examples_.assign(std::make_move_iterator(firstValidation),
                                std::make_move_iterator(examples_.end()));
    examples_.resize(trainingCount);
    if (!labels_.empty())
        labels_.resize(trainingCount);

    return {std::move(*this), std::move(validation)};
}
