#include "StandardNN.h"

#include <stdexcept>

StandardNN::Config StandardNN::lettersConfig(std::size_t inputSize, std::size_t hiddenWidth, int classifications)
{
    return Config{
        .inputSize = inputSize,
        .neurons = {hiddenWidth},
        .activations = {"gelu"},
        .classifications = classifications,
        .finalActivation = "softmax",
        .dropout = {0.35f}
    };
}

StandardNN::StandardNN(const Config& config)
{
    if (config.inputSize == 0)
        throw std::invalid_argument("StandardNN needs at least one input.");
    if (config.classifications <= 0)
        throw std::invalid_argument("StandardNN needs at least one output class.");
    if (config.neurons.size() != config.activations.size())
        throw std::invalid_argument("Provide one activation for each hidden layer.");
    if (!config.dropout.empty() && config.dropout.size() != config.neurons.size())
        throw std::invalid_argument("Provide one dropout rate for each hidden layer.");

    std::mt19937 rng(config.seed);
    std::size_t inputs = config.inputSize;
    layers_.reserve(config.neurons.size() + 1);
    for (std::size_t i = 0; i < config.neurons.size(); ++i)
    {
        const auto activation = parseActivation(config.activations[i]);
        const float dropout = config.dropout.empty() ? 0.0f : config.dropout[i];
        layers_.emplace_back(inputs, config.neurons[i], activation, dropout, rng);
        inputs = config.neurons[i];
    }
    const auto outputActivation = parseActivation(config.finalActivation, true);
    layers_.emplace_back(inputs, static_cast<std::size_t>(config.classifications), outputActivation, 0.0f, rng);
}

StandardNN::Layer::Layer(std::size_t inputs, std::size_t neurons, Activation function,
                         float dropoutRate, std::mt19937& rng)
    : inputSize(inputs), activation(function), dropout(dropoutRate)
{
    validateDropout(dropout);
    if (neurons == 0)
        throw std::invalid_argument("Every hidden layer needs at least one neuron.");
    if (neurons > weights.max_size() / inputSize)
        throw std::length_error("Too many weights in a dense layer.");

    biases.resize(neurons, 0.0f);
    weights.resize(neurons * inputSize);
    const float scale = initialWeightScale(activation, static_cast<float>(inputSize), static_cast<float>(neurons));
    std::normal_distribution<float> distribution(0.0f, scale);
    for (float& weight : weights)
        weight = distribution(rng);
}

std::size_t StandardNN::inputSize() const noexcept
{
    return layers_.front().inputSize;
}

std::size_t StandardNN::outputSize() const noexcept
{
    return layers_.back().biases.size();
}

StandardNN::LayerInfo StandardNN::layer(std::size_t index) const
{
    const auto& layer = layers_.at(index);
    return {layer.inputSize, layer.biases.size(), layer.activation, layer.weights, layer.biases, layer.dropout};
}

LayerParameters StandardNN::parameters(std::size_t index)
{
    auto& layer = layers_.at(index);
    return {layer.weights, layer.biases};
}

std::vector<float> StandardNN::LayerInfo::backward(std::span<const float> input,
                                                    std::span<const float> delta,
                                                    LayerGradients& gradients) const
{
    if (input.size() != inputSize || delta.size() != outputSize ||
        gradients.weights.size() != weights.size() || gradients.biases.size() != outputSize)
        throw std::invalid_argument("Dense layer gradient dimensions do not match.");

    std::vector<float> inputGradient(inputSize, 0.0f);
    for (std::size_t neuron = 0; neuron < outputSize; ++neuron)
    {
        const float error = delta[neuron];
        gradients.biases[neuron] += error;
        const auto offset = neuron * inputSize;
        for (std::size_t i = 0; i < inputSize; ++i)
        {
            gradients.weights[offset + i] += error * input[i];
            inputGradient[i] += weights[offset + i] * error;
        }
    }
    return inputGradient;
}

std::span<const float> StandardNN::ForwardCache::layerInput(std::size_t index) const
{
    if (index >= layers.size())
        throw std::out_of_range("Invalid dense layer index.");
    if (index == 0)
        return input;
    return layers[index - 1].output();
}

std::span<const float> StandardNN::ForwardCache::output() const noexcept
{
    if (layers.empty())
        return {};
    return layers.back().output();
}

void StandardNN::validateInput(std::span<const float> input) const
{
    if (input.size() != inputSize())
        throw std::invalid_argument("StandardNN input length does not match its configured input size.");
}

std::vector<float> StandardNN::forward(std::span<const float> input) const
{
    validateInput(input);
    std::vector<float> output;
    for (const auto& layer : layers_)
    {
        output = layer.forward(input, nullptr);
        input = output;
    }
    return output;
}

StandardNN::ForwardCache StandardNN::forwardWithCache(std::span<const float> input) const
{
    return forwardCached(input, nullptr);
}

StandardNN::ForwardCache StandardNN::forwardTraining(std::span<const float> input, std::mt19937& rng) const
{
    return forwardCached(input, &rng);
}

StandardNN::ForwardCache StandardNN::forwardCached(std::span<const float> input, std::mt19937* rng) const
{
    validateInput(input);
    ForwardCache cache;
    cache.input.assign(input.begin(), input.end());
    cache.layers.reserve(layers_.size());
    for (const auto& layer : layers_)
    {
        auto& values = cache.layers.emplace_back();
        values.activations = layer.forward(input, &values.preActivations);
        if (rng)
            applyDropout(values, layer.dropout, 1, *rng);
        input = values.output();
    }
    return cache;
}

std::vector<float> StandardNN::Layer::forward(std::span<const float> input,
                                              std::vector<float>* preActivations) const
{
    std::vector<float> output(biases.size());
    for (std::size_t neuron = 0; neuron < biases.size(); ++neuron)
    {
        const auto* row = weights.data() + neuron * inputSize;
        // Accumulate in double precision for wide inputs such as the 6,272 CNN features.
        double sum = biases[neuron];
        for (std::size_t i = 0; i < inputSize; ++i)
            sum += static_cast<double>(row[i]) * input[i];
        output[neuron] = static_cast<float>(sum);
    }
    if (preActivations)
        *preActivations = output;
    applyActivation(activation, output);
    return output;
}
