#include "Backprop.h"
#include "EMNIST Project.h"
#include "LetterCanvas.h"
#include "Model.h"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <iostream>
#include <numeric>
#include <stdexcept>

namespace
{
    void checkLetterCanvas()
    {
        LetterCanvas canvas;
        const auto drawL = [&](int x, int y)
        {
            canvas.stroke(x, y, x, y + 280);
            canvas.stroke(x, y + 280, x + 150, y + 280);
            return canvas.image();
        };
        const auto letter = drawL(50, 50);
        constexpr auto side = DataManip::side;
        // The upright L has ink in the upper left and lower right, with a blank upper right.
        if (canvas.empty() || letter[6 * side + 8] < 0.5f || letter[23 * side + 18] < 0.5f ||
            letter[6 * side + 18] != 0.0f || letter.front() != 0.0f ||
            !std::ranges::all_of(letter, [](float pixel) { return pixel >= 0.0f && pixel <= 1.0f; }))
            throw std::runtime_error("Incorrect letter orientation, scale or intensity.");
        canvas.clear();
        if (!canvas.empty() || canvas.image() != LetterCanvas::Image{} || drawL(130, 105) != letter)
            throw std::runtime_error("Letter clearing or centering failed.");
    }

    void checkModelRoundTrip(const Model& model, const DataManip::Examples& images)
    {
        const auto path = std::filesystem::temp_directory_path() /
                          ("emnist-test-" + std::to_string(std::random_device{}()) + ".bin");
        model.save(path);
        const auto restored = Model::load(path);
        if (restored.labelOffset != model.labelOffset || restored.cnn.has_value() != model.cnn.has_value() ||
            restored.classifier.layerCount() != model.classifier.layerCount())
            throw std::runtime_error("Model architecture changed on load.");
        if (model.cnn)
        {
            if (restored.cnn->blockCount() != model.cnn->blockCount())
                throw std::runtime_error("CNN block count changed on load.");
            for (std::size_t i = 0; i < model.cnn->blockCount(); ++i)
            {
                const auto before = model.cnn->block(i);
                const auto after = restored.cnn->block(i);
                if (before.poolSize != after.poolSize || before.activation != after.activation ||
                    before.spatialDropout != after.spatialDropout ||
                    !std::ranges::equal(before.weights, after.weights) ||
                    !std::ranges::equal(before.biases, after.biases) ||
                    !std::ranges::equal(before.scales, after.scales) ||
                    !std::ranges::equal(before.runningMean, after.runningMean) ||
                    !std::ranges::equal(before.runningVariance, after.runningVariance))
                    throw std::runtime_error("CNN block changed on load.");
            }
        }
        for (std::size_t i = 0; i < model.classifier.layerCount(); ++i)
        {
            const auto before = model.classifier.layer(i);
            const auto after = restored.classifier.layer(i);
            if (before.activation != after.activation || before.dropout != after.dropout ||
                !std::ranges::equal(before.weights, after.weights) ||
                !std::ranges::equal(before.biases, after.biases))
                throw std::runtime_error("Dense layer changed on load.");
        }
        for (const auto& image : images)
        {
            if (model.predict(image) != restored.predict(image))
                throw std::runtime_error("Predictions changed on load.");
        }

        std::filesystem::resize_file(path, std::filesystem::file_size(path) - 1);
        bool rejected = false;
        try
        {
            (void)Model::load(path);
        }
        catch (const std::runtime_error&)
        {
            rejected = true;
        }
        std::filesystem::remove(path);
        if (!rejected)
            throw std::runtime_error("Accepted a truncated model file.");
    }

    // Compare the analytic gradient with the slope of the actual forward-pass loss.
    void checkGradient(float& parameter, float gradient, const auto& loss)
    {
        constexpr float step = 0.001f;
        const float original = parameter;
        parameter = original + step;
        const double plus = loss();
        parameter = original - step;
        const double minus = loss();
        parameter = original;

        const double numerical = (plus - minus) / (2 * step);
        if (!std::isfinite(gradient) || std::abs(gradient - numerical) > 0.0005)
        {
            std::cerr << "Expected " << numerical << " but calculated " << gradient << '\n';
            throw std::runtime_error("Backpropagation disagrees with the numerical gradient.");
        }
    }

    void checkLayer(LayerParameters parameters, const LayerGradients& gradients, const auto& loss)
    {
        for (std::size_t i = 0; i < parameters.weights.size(); ++i)
            checkGradient(parameters.weights[i], gradients.weights.at(i), loss);
        for (std::size_t i = 0; i < parameters.biases.size(); ++i)
            checkGradient(parameters.biases[i], gradients.biases.at(i), loss);
        for (std::size_t i = 0; i < parameters.scales.size(); ++i)
            checkGradient(parameters.scales[i], gradients.scales.at(i), loss);
    }

    void checkPrediction(const StandardNN& classifier, std::span<const float> features, std::size_t hiddenWidth)
    {
        const auto prediction = classifier.forwardWithCache(features);
        const auto probabilities = prediction.output();
        const double total = std::accumulate(probabilities.begin(), probabilities.end(), 0.0);
        if (prediction.layers[0].output().size() != hiddenWidth || probabilities.size() != 26 ||
            !std::ranges::all_of(probabilities, [](float p) { return p >= 0.0f && p <= 1.0f; }) ||
            std::abs(total - 1.0) > 1e-6)
            throw std::runtime_error("Invalid Letters prediction.");
    }

    void checkReluArchitecture(ReluCnnPreset preset, std::size_t firstFilters, std::size_t secondFilters,
                               std::size_t hiddenWidth)
    {
        const ConvNN cnn(preset.convolution());
        const std::vector<float> image(DataManip::pixelsPerImage, 0.5f);
        const auto features = cnn.forwardWithCache(image);
        if (cnn.blockCount() != 2 || cnn.outputSize() != 49 * secondFilters)
            throw std::runtime_error("Incorrect two-block CNN dimensions.");
        for (std::size_t i = 0; i < cnn.blockCount(); ++i)
        {
            const auto block = cnn.block(i);
            const std::size_t filters = i == 0 ? firstFilters : secondFilters;
            const std::size_t side = i == 0 ? 28 : 14;
            if (block.outputChannels != filters || block.inputSide != side || block.outputSide != side / 2 ||
                block.poolSize != 2 || block.activation != Activation::Relu || !block.scales.empty() ||
                block.spatialDropout != 0.0f ||
                features.blocks[i].convolution.activations.size() != filters * side * side ||
                features.blocks[i].output().size() != filters * side * side / 4)
                throw std::runtime_error("Incorrect convolution or pooling configuration.");
        }
        const StandardNN classifier(preset.classifier(cnn.outputSize()));
        if (classifier.layerCount() != 2 || classifier.layer(0).outputSize != hiddenWidth ||
            classifier.layer(0).activation != Activation::Relu || classifier.layer(0).dropout != 0.0f ||
            classifier.layer(1).activation != Activation::Softmax || classifier.layer(1).dropout != 0.0f)
            throw std::runtime_error("Incorrect two-block classifier configuration.");
        checkPrediction(classifier, features.output(), hiddenWidth);
    }

    void checkLettersArchitecture()
    {
        const ConvNN cnn(ConvNN::lettersConfig());
        constexpr std::size_t sizes[] = {28, 28, 14, 14, 7, 7, 7};
        constexpr std::size_t filters[] = {32, 32, 32, 64, 64, 128, 128};
        constexpr std::size_t pools[] = {0, 0, 2, 0, 2, 0, 0};
        constexpr float dropout[] = {0, 0, 0, 0, 0.10f, 0, 0.15f};
        if (cnn.blockCount() != 7 || cnn.outputSize() != 6272)
            throw std::runtime_error("Incorrect Letters CNN dimensions.");
        const std::vector<float> image(DataManip::pixelsPerImage, 0.5f);
        const auto features = cnn.forwardWithCache(image);
        for (std::size_t i = 0; i < cnn.blockCount(); ++i)
        {
            const auto block = cnn.block(i);
            if (block.outputSide != sizes[i] || block.outputChannels != filters[i] ||
                block.poolSize != pools[i] || block.spatialDropout != dropout[i] ||
                block.activation != Activation::Gelu || block.scales.size() != filters[i] ||
                features.blocks[i].output().size() != sizes[i] * sizes[i] * filters[i])
                throw std::runtime_error("Incorrect Letters block configuration.");
        }

        const StandardNN classifier(StandardNN::lettersConfig(cnn.outputSize()));
        if (classifier.layerCount() != 2 || classifier.inputSize() != 6272 ||
            classifier.layer(0).outputSize != 256 || classifier.layer(0).activation != Activation::Gelu ||
            classifier.layer(0).dropout != 0.35f || classifier.outputSize() != 26 ||
            classifier.layer(1).activation != Activation::Softmax || classifier.layer(1).dropout != 0.0f)
            throw std::runtime_error("Incorrect Letters classifier configuration.");

        checkPrediction(classifier, features.output(), 256);
    }

    void checkBatchNormalization(const DataManip::Examples& images, const std::vector<int>& labels)
    {
        // Keep pooling out of this check so a perturbation cannot change the winning pixel.
        ConvNN cnn(ConvNN::Config{.blocks = {{3, 0, "gelu", true, 0.25f}, {2, 0, "gelu", true}}});
        StandardNN classifier({.inputSize = cnn.outputSize(), .neurons = {6}, .activations = {"gelu"},
                               .classifications = 3, .dropout = {0.35f}});
        Backprop trainer(cnn, classifier, 0.01f);
        const auto gradients = trainer.computeGradients(images, labels);
        // Replay the same masks on each side of the finite difference.
        const auto loss = [&]()
        {
            std::mt19937 rng(42);
            const auto batch = cnn.forwardTraining(images, rng);
            double total = 0.0;
            for (std::size_t n = 0; n < images.size(); ++n)
            {
                const auto dense = classifier.forwardTraining(batch.samples[n].output(), rng);
                total -= std::log(static_cast<double>(dense.output()[labels[n]]));
            }
            return total / images.size();
        };

        for (std::size_t i = 0; i < cnn.blockCount(); ++i)
            checkLayer(cnn.parameters(i), gradients.convolution.at(i), loss);
        // Sample each hidden neuron's weights across both feature maps.
        auto hidden = classifier.parameters(0);
        for (std::size_t i = 0; i < hidden.biases.size(); ++i)
        {
            const std::size_t start = i * cnn.outputSize();
            for (std::size_t pixel : {std::size_t{0}, cnn.outputSize() / 2, cnn.outputSize() - 1})
                checkGradient(hidden.weights[start + pixel], gradients.dense[0].weights[start + pixel], loss);
            checkGradient(hidden.biases[i], gradients.dense[0].biases[i], loss);
        }
        checkLayer(classifier.parameters(1), gradients.dense.at(1), loss);

        const auto before = cnn.forwardWithCache(images[0]);
        const auto after = cnn.forwardWithCache(images[0]);
        if (!before.blocks[0].convolution.dropoutMask.empty() || !std::ranges::equal(before.output(), after.output()) ||
            cnn.block(0).runningMean[0] != 0.0f || cnn.block(0).runningVariance[0] != 1.0f)
            throw std::runtime_error("Inference or gradient inspection changed the model.");
        trainer.trainBatch(images, labels);
        if (cnn.block(0).runningMean[0] == 0.0f || cnn.block(0).runningVariance[0] == 1.0f)
            throw std::runtime_error("Training failed to update the running statistics.");
        checkModelRoundTrip({cnn, classifier}, images);
    }
}

int main() try
{
    checkLetterCanvas();
    checkReluArchitecture(compactCNN, 16, 32, 64);
    checkReluArchitecture(wideCNN, 32, 64, 128);
    checkLettersArchitecture();
    // Two images exercise batch averaging. Pooling by three leaves partial windows at the edges.
    std::vector<std::vector<float>> images(2, std::vector<float>(DataManip::pixelsPerImage));
    const std::vector<int> labels{1, 0};
    for (std::size_t i = 0; i < images.size(); ++i)
        for (std::size_t j = 0; j < images[i].size(); ++j)
            images[i][j] = 0.5f + 0.25f * std::sin(0.119f * j + 0.7f * i) + 0.1f * std::cos(0.41f * j);

    checkBatchNormalization(images, labels);
    Model dense{std::nullopt, StandardNN({DataManip::pixelsPerImage, {4, 3}, {"leaky_relu", "tanh"}, 3}), 0};
    Backprop(dense.classifier).trainBatch(images, labels);
    checkModelRoundTrip(dense, images);
    ConvNN cnn(ConvNN::Config{.blocks = {{2, 3, "tanh"}, {2, 3, "sigmoid"}}});
    StandardNN classifier({cnn.outputSize(), {3}, {"tanh"}, 3});
    Backprop trainer(cnn, classifier, 0.05f);
    const auto gradients = trainer.computeGradients(images, labels);
    const auto loss = [&]()
    {
        double total = 0.0;
        for (std::size_t i = 0; i < images.size(); ++i)
        {
            const auto probabilities = classifier.forward(cnn.forward(images[i]));
            total -= std::log(static_cast<double>(probabilities[labels[i]]));
        }
        return total / images.size();
    };

    for (std::size_t i = 0; i < cnn.blockCount(); ++i)
        checkLayer(cnn.parameters(i), gradients.convolution.at(i), loss);
    for (std::size_t i = 0; i < classifier.layerCount(); ++i)
        checkLayer(classifier.parameters(i), gradients.dense.at(i), loss);

    const double before = loss();
    trainer.trainBatch(images, labels);
    if (!(loss() < before))
    {
        std::cerr << "The training step failed to reduce loss.\n";
        return 1;
    }
    return 0;
}
catch (const std::exception& error)
{
    std::cerr << error.what() << '\n';
    return 1;
}
