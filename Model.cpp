#include "Model.h"
#include "DataManip.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iterator>
#include <limits>
#include <random>
#include <stdexcept>
#include <utility>

namespace
{
    // Version 1 uses little-endian uint32 fields and IEEE 754 binary32 values.
    static_assert(std::endian::native == std::endian::little);
    static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559);
    constexpr char magic[] = "EMNIST";
    constexpr std::uint32_t version = 1;
    constexpr std::size_t maxLayers = 256;

    // The position in this table is the on-disk ID, independent of enum ordering.
    constexpr std::pair<Activation, const char*> activations[] = {
        {Activation::Relu, "relu"}, {Activation::LeakyRelu, "leaky_relu"},
        {Activation::Gelu, "gelu"}, {Activation::Sigmoid, "sigmoid"},
        {Activation::Tanh, "tanh"}, {Activation::Linear, "linear"},
        {Activation::Softmax, "softmax"}
    };

    void writeNumber(std::ostream& file, std::size_t value)
    {
        if (value > std::numeric_limits<std::uint32_t>::max())
            throw std::length_error("Model dimension is too large.");
        const auto field = static_cast<std::uint32_t>(value);
        file.write(reinterpret_cast<const char*>(&field), sizeof(field));
    }

    std::uint32_t readNumber(std::istream& file)
    {
        std::uint32_t field;
        if (!file.read(reinterpret_cast<char*>(&field), sizeof(field)))
            throw std::runtime_error("Incomplete model header.");
        return field;
    }

    void writeActivation(std::ostream& file, Activation activation)
    {
        const auto entry = std::ranges::find(activations, activation, &std::pair<Activation, const char*>::first);
        if (entry == std::end(activations))
            throw std::invalid_argument("Unknown model activation.");
        writeNumber(file, entry - std::begin(activations));
    }

    const char* readActivation(std::istream& file)
    {
        const auto id = readNumber(file);
        if (id >= std::size(activations))
            throw std::runtime_error("Unknown activation in model file.");
        return activations[id].second;
    }

    void checkValues(std::span<const float> values)
    {
        if (!std::ranges::all_of(values, [](float value) { return std::isfinite(value); }))
            throw std::runtime_error("Model contains a non-finite value.");
    }

    void writeValues(std::ostream& file, std::span<const float> values)
    {
        checkValues(values);
        if (!values.empty())
            file.write(reinterpret_cast<const char*>(values.data()), values.size_bytes());
    }

    void readValues(std::istream& file, std::span<float> values)
    {
        if (!values.empty() && !file.read(reinterpret_cast<char*>(values.data()), values.size_bytes()))
            throw std::runtime_error("Incomplete model parameters.");
        checkValues(values);
    }

    float readDropout(std::istream& file)
    {
        float rate;
        readValues(file, {&rate, 1});
        validateDropout(rate);
        return rate;
    }

    void writeModel(std::ostream& file, const Model& model)
    {
        const auto& [cnn, classifier, labelOffset] = model;
        const auto blocks = cnn ? cnn->blockCount() : 0;
        const auto inputs = cnn ? cnn->outputSize() : DataManip::pixelsPerImage;
        if (classifier.inputSize() != inputs || blocks > maxLayers || classifier.layerCount() > maxLayers ||
            labelOffset < 0 || labelOffset > 255 || classifier.outputSize() > 256u - labelOffset)
            throw std::invalid_argument("Invalid EMNIST model dimensions or label range.");

        file.write(magic, sizeof(magic) - 1);
        writeNumber(file, version);
        writeNumber(file, DataManip::side);
        writeNumber(file, labelOffset);
        writeNumber(file, blocks);
        writeNumber(file, classifier.layerCount());
        writeNumber(file, inputs);
        for (std::size_t i = 0; i < blocks; ++i)
        {
            const auto block = cnn->block(i);
            writeNumber(file, block.outputChannels);
            writeNumber(file, block.poolSize);
            writeActivation(file, block.activation);
            writeNumber(file, !block.scales.empty());
            writeValues(file, {&block.spatialDropout, 1});
        }
        for (std::size_t i = 0; i < classifier.layerCount(); ++i)
        {
            const auto layer = classifier.layer(i);
            writeNumber(file, layer.outputSize);
            writeActivation(file, layer.activation);
            writeValues(file, {&layer.dropout, 1});
        }

        // The architecture determines every array length and the order of its values.
        for (std::size_t i = 0; i < blocks; ++i)
        {
            const auto block = cnn->block(i);
            writeValues(file, block.weights);
            writeValues(file, block.biases);
            writeValues(file, block.scales);
            writeValues(file, block.runningMean);
            writeValues(file, block.runningVariance);
        }
        for (std::size_t i = 0; i < classifier.layerCount(); ++i)
        {
            const auto layer = classifier.layer(i);
            writeValues(file, layer.weights);
            writeValues(file, layer.biases);
        }
    }

    // Check the complete payload before constructing layers from file-supplied dimensions.
    void checkSize(const ConvNN::Config& cnn, const StandardNN::Config& dense, std::uint64_t bytes)
    {
        const auto consume = [&bytes](std::uint64_t count, std::uint64_t valuesPerUnit)
        {
            if (count == 0 || count > bytes / sizeof(float) / valuesPerUnit)
                throw std::runtime_error("Model dimensions exceed the available parameter data.");
            bytes -= count * valuesPerUnit * sizeof(float);
        };

        std::uint64_t channels = 1;
        std::uint64_t side = DataManip::side;
        for (const auto& block : cnn.blocks)
        {
            if (block.poolSize == 1 || block.poolSize > side)
                throw std::runtime_error("Invalid pooling size in model file.");
            consume(block.filters, channels * ConvNN::kernelArea + (block.batchNorm ? 4 : 1));
            channels = block.filters;
            if (block.poolSize)
                side = (side + block.poolSize - 1) / block.poolSize;
        }
        if (channels * side * side != dense.inputSize)
            throw std::runtime_error("Model feature count does not match the classifier input.");
        std::uint64_t inputs = dense.inputSize;
        for (auto width : dense.neurons)
        {
            consume(width, inputs + 1);
            inputs = width;
        }
        consume(dense.classifications, inputs + 1);
        if (bytes != 0)
            throw std::runtime_error("Unexpected trailing data in model file.");
    }
}

std::vector<float> Model::predict(std::span<const float> image) const
{
    return cnn ? classifier.forward(cnn->forward(image)) : classifier.forward(image);
}

void Model::save(const std::filesystem::path& path) const
{
    if (!path.parent_path().empty())
        std::filesystem::create_directories(path.parent_path());

    // Publish only a complete file, keeping an existing model intact if writing fails.
    auto temporary = path;
    temporary += "." + std::to_string(std::random_device{}()) + ".tmp";
    try
    {
        std::ofstream file(temporary, std::ios::binary);
        file.exceptions(std::ios::badbit | std::ios::failbit);
        writeModel(file, *this);
        file.close();
        std::filesystem::rename(temporary, path);
    }
    catch (...)
    {
        std::error_code ignored;
        std::filesystem::remove(temporary, ignored);
        throw;
    }
}

Model Model::load(const std::filesystem::path& path)
{
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    if (!file)
        throw std::runtime_error("Cannot open model file: " + path.string());
    const auto end = file.tellg();
    file.seekg(0);
    char signature[sizeof(magic) - 1];
    if (!file.read(signature, sizeof(signature)) || !std::equal(std::begin(signature), std::end(signature), magic))
        throw std::runtime_error("Expected an EMNIST model file.");
    if (readNumber(file) != version || readNumber(file) != DataManip::side)
        throw std::runtime_error("Unsupported model version or image size.");

    const auto offset = readNumber(file);
    const auto blocks = readNumber(file);
    const auto layers = readNumber(file);
    if (offset > 255 || blocks > maxLayers || layers == 0 || layers > maxLayers)
        throw std::runtime_error("Invalid model header.");

    ConvNN::Config convolution;
    StandardNN::Config dense;
    dense.inputSize = readNumber(file);
    for (std::size_t i = 0; i < blocks; ++i)
    {
        ConvNN::BlockConfig block;
        block.filters = readNumber(file);
        block.poolSize = readNumber(file);
        block.activation = readActivation(file);
        const auto normalization = readNumber(file);
        if (normalization > 1)
            throw std::runtime_error("Invalid batch normalization flag.");
        block.batchNorm = normalization != 0;
        block.spatialDropout = readDropout(file);
        convolution.blocks.push_back(std::move(block));
    }
    for (std::size_t i = 1; i < layers; ++i)
    {
        dense.neurons.push_back(readNumber(file));
        dense.activations.push_back(readActivation(file));
        dense.dropout.push_back(readDropout(file));
    }
    const auto classes = readNumber(file);
    if (classes == 0 || classes > 256 - offset)
        throw std::runtime_error("Invalid model label range.");
    dense.classifications = static_cast<int>(classes);
    dense.finalActivation = readActivation(file);
    if (readDropout(file) != 0.0f)
        throw std::runtime_error("The output layer cannot use dropout.");
    checkSize(convolution, dense, end - file.tellg());

    Model model{std::nullopt, StandardNN(dense), static_cast<int>(offset)};
    if (blocks)
        model.cnn.emplace(convolution);
    for (std::size_t i = 0; i < blocks; ++i)
    {
        auto parameters = model.cnn->parameters(i);
        readValues(file, parameters.weights);
        readValues(file, parameters.biases);
        readValues(file, parameters.scales);
        if (!parameters.scales.empty())
        {
            ConvNN::BatchStatistics stats;
            stats.mean.resize(parameters.scales.size());
            stats.variance.resize(parameters.scales.size());
            readValues(file, stats.mean);
            readValues(file, stats.variance);
            model.cnn->restoreRunningStatistics(i, std::move(stats));
        }
    }
    for (std::size_t i = 0; i < layers; ++i)
    {
        auto parameters = model.classifier.parameters(i);
        readValues(file, parameters.weights);
        readValues(file, parameters.biases);
    }
    return model;
}
