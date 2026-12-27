#include "Backprop.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <utility>

namespace
{
    void average(Backprop::Metrics& metrics, std::size_t count)
    {
        metrics.loss /= count;
        metrics.accuracy /= count;
    }

    void averageGradients(std::vector<LayerGradients>& layers, std::size_t count)
    {
        const float scale = 1.0f / static_cast<float>(count);
        for (auto& layer : layers)
        {
            for (float& weight : layer.weights)
                weight *= scale;
            for (float& bias : layer.biases)
                bias *= scale;
            for (float& gamma : layer.scales)
                gamma *= scale;
        }
    }

    // Reuse the batch buffers for proposed values. Commit only after all updates are finite.
    void prepareUpdate(std::span<const float> parameters, std::span<float> changes, float learningRate)
    {
        for (std::size_t i = 0; i < changes.size(); ++i)
        {
            changes[i] = parameters[i] - learningRate * changes[i];
            if (!std::isfinite(changes[i]))
                throw std::overflow_error("Non-finite parameter update. The batch was rejected.");
        }
    }
}

Backprop::Backprop(StandardNN& classifier, float learningRate, Loss loss, std::uint32_t seed)
    : classifier_(classifier), learningRate_(learningRate), loss_(loss), rng_(seed)
{
    if (!std::isfinite(learningRate) || learningRate <= 0.0f)
        throw std::invalid_argument("Learning rate must be positive and finite.");
    if (loss == Loss::CrossEntropy && classifier.layer(classifier.layerCount() - 1).activation != Activation::Softmax)
        throw std::invalid_argument("Cross-entropy requires a softmax output layer.");
}

Backprop::Backprop(ConvNN& cnn, StandardNN& classifier, float learningRate, Loss loss, std::uint32_t seed)
    : Backprop(classifier, learningRate, loss, seed)
{
    if (cnn.outputSize() != classifier.inputSize())
        throw std::invalid_argument("CNN output size must match the classifier input size.");
    cnn_ = &cnn;
}

void Backprop::validateBatch(std::span<const std::vector<float>> examples, std::span<const int> labels) const
{
    if (examples.empty() || examples.size() != labels.size())
        throw std::invalid_argument("The batch needs at least one example and one label per example.");

    const auto width = cnn_ ? DataManip::pixelsPerImage : classifier_.inputSize();
    for (std::size_t i = 0; i < examples.size(); ++i)
    {
        if (examples[i].size() != width)
            throw std::invalid_argument("Example width does not match the network input.");
        if (labels[i] < 0 || static_cast<std::size_t>(labels[i]) >= classifier_.outputSize())
            throw std::out_of_range("Class label is outside the classifier output range.");
        for (float value : examples[i])
            if (!std::isfinite(value))
                throw std::invalid_argument("Example contains a non-finite input.");
    }
}

Backprop::Metrics Backprop::score(const ActivationCache& output, int target, ConfusionMatrix* confusion) const
{
    const auto& predictions = output.activations;
    const auto best = std::max_element(predictions.begin(), predictions.end());
    const auto predicted = static_cast<std::size_t>(best - predictions.begin());
    if (confusion)
        ++(*confusion)[target][predicted];
    Metrics result;
    result.accuracy = predicted == static_cast<std::size_t>(target) ? 1.0 : 0.0;

    if (loss_ == Loss::CrossEntropy)
    {
        // Use logits so a target probability rounded to zero still has a finite loss.
        const auto& logits = output.preActivations;
        const double largest = *std::max_element(logits.begin(), logits.end());
        double sum = 0.0;
        for (float logit : logits)
            sum += std::exp(logit - largest);
        result.loss = (largest - logits[target]) + std::log(sum);
    }
    else
    {
        for (std::size_t i = 0; i < predictions.size(); ++i)
        {
            const double error = predictions[i] - (i == static_cast<std::size_t>(target) ? 1.0 : 0.0);
            result.loss += error * error;
        }
        result.loss /= predictions.size();
    }
    if (!std::isfinite(result.loss))
        throw std::overflow_error("The network produced a non-finite loss.");
    return result;
}

std::vector<float> Backprop::outputGradient(const ActivationCache& output, int target) const
{
    // Softmax and cross-entropy together give dLoss/dLogit = probability - one-hot target.
    auto delta = output.activations;
    delta[target] -= 1.0f;
    if (loss_ == Loss::MeanSquaredError)
    {
        const float scale = 2.0f / static_cast<float>(delta.size());
        for (float& error : delta)
            error *= scale;
        backwardActivation(classifier_.layer(classifier_.layerCount() - 1).activation, output, delta);
    }
    return delta;
}

Backprop::Gradients Backprop::computeGradients(std::span<const std::vector<float>> examples,
                                               std::span<const int> labels) const
{
    // Gradient inspection must not advance the dropout stream or change running statistics.
    auto rng = rng_;
    return calculate(examples, labels, rng);
}

Backprop::Gradients Backprop::calculate(std::span<const std::vector<float>> examples,
                                        std::span<const int> labels, std::mt19937& rng) const
{
    validateBatch(examples, labels);
    Gradients result;
    for (std::size_t i = 0; i < classifier_.layerCount(); ++i)
    {
        const auto layer = classifier_.layer(i);
        result.dense.push_back({std::vector<float>(layer.weights.size()), std::vector<float>(layer.biases.size())});
    }
    ConvNN::BatchCache conv;
    std::vector<std::vector<float>> featureGradients;
    if (cnn_)
    {
        for (std::size_t i = 0; i < cnn_->blockCount(); ++i)
        {
            const auto block = cnn_->block(i);
            result.convolution.push_back({std::vector<float>(block.weights.size()),
                                          std::vector<float>(block.biases.size()),
                                          std::vector<float>(block.scales.size())});
        }
        conv = cnn_->forwardTraining(examples, rng);
        featureGradients.reserve(examples.size());
    }

    for (std::size_t sample = 0; sample < examples.size(); ++sample)
    {
        const std::span<const float> input = cnn_ ? conv.samples[sample].output() : examples[sample];
        const auto dense = classifier_.forwardTraining(input, rng);
        const auto& output = dense.layers.back();
        const auto metrics = score(output, labels[sample]);
        result.metrics.loss += metrics.loss;
        result.metrics.accuracy += metrics.accuracy;

        auto delta = outputGradient(output, labels[sample]);
        for (std::size_t i = classifier_.layerCount(); i-- > 0;)
        {
            const auto layer = classifier_.layer(i);
            if (i + 1 != classifier_.layerCount())
                backwardActivation(layer.activation, dense.layers[i], delta);
            delta = layer.backward(dense.layerInput(i), delta, result.dense[i]);
        }
        if (cnn_)
            featureGradients.push_back(std::move(delta));
    }
    if (cnn_)
    {
        cnn_->backwardTraining(conv, featureGradients, result.convolution);
        result.statistics = std::move(conv.statistics);
    }
    average(result.metrics, examples.size());
    averageGradients(result.dense, examples.size());
    averageGradients(result.convolution, examples.size());
    return result;
}

Backprop::Metrics Backprop::trainBatch(std::span<const std::vector<float>> examples, std::span<const int> labels)
{
    auto rng = rng_;
    auto gradients = calculate(examples, labels, rng);
    const auto prepare = [this](LayerParameters params, LayerGradients& changes)
    {
        prepareUpdate(params.weights, changes.weights, learningRate_);
        prepareUpdate(params.biases, changes.biases, learningRate_);
        prepareUpdate(params.scales, changes.scales, learningRate_);
    };
    for (std::size_t i = 0; i < gradients.dense.size(); ++i)
        prepare(classifier_.parameters(i), gradients.dense[i]);
    for (std::size_t i = 0; i < gradients.convolution.size(); ++i)
        prepare(cnn_->parameters(i), gradients.convolution[i]);

    const auto commit = [](LayerParameters params, const LayerGradients& changes)
    {
        std::copy(changes.weights.begin(), changes.weights.end(), params.weights.begin());
        std::copy(changes.biases.begin(), changes.biases.end(), params.biases.begin());
        std::copy(changes.scales.begin(), changes.scales.end(), params.scales.begin());
    };
    if (cnn_)
        cnn_->updateRunningStatistics(gradients.statistics);
    for (std::size_t i = 0; i < gradients.dense.size(); ++i)
        commit(classifier_.parameters(i), gradients.dense[i]);
    for (std::size_t i = 0; i < gradients.convolution.size(); ++i)
        commit(cnn_->parameters(i), gradients.convolution[i]);
    rng_ = rng;
    return gradients.metrics;
}

Backprop::Metrics Backprop::trainEpoch(const DataManip& data, std::size_t batchSize)
{
    if (batchSize == 0)
        throw std::invalid_argument("Batch size must be positive.");
    const std::span<const std::vector<float>> examples = data.examples();
    const std::span<const int> labels = data.labels();
    validateBatch(examples, labels);
    Metrics result;
    for (std::size_t start = 0; start < examples.size();)
    {
        const auto count = std::min(batchSize, examples.size() - start);
        const auto metrics = trainBatch(examples.subspan(start, count), labels.subspan(start, count));
        result.loss += metrics.loss * count;
        result.accuracy += metrics.accuracy * count;
        start += count;
    }
    average(result, examples.size());
    return result;
}

Backprop::Metrics Backprop::evaluate(const DataManip& data, ConfusionMatrix* confusion) const
{
    validateBatch(data.examples(), data.labels());
    if (confusion)
    {
        const auto classes = classifier_.outputSize();
        confusion->assign(classes, std::vector<std::size_t>(classes));
    }
    Metrics result;
    for (std::size_t i = 0; i < data.examples().size(); ++i)
    {
        std::span<const float> input = data.examples()[i];
        std::vector<float> features;
        if (cnn_)
        {
            features = cnn_->forward(input);
            input = features;
        }
        const auto dense = classifier_.forwardWithCache(input);
        const auto metrics = score(dense.layers.back(), data.labels()[i], confusion);
        result.loss += metrics.loss;
        result.accuracy += metrics.accuracy;
    }
    average(result, data.examples().size());
    return result;
}
