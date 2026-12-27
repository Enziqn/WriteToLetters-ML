// EMNIST Project.cpp : Defines the entry point for the application.
//

#include "EMNIST Project.h"
#include "Backprop.h"
#include "ConvNN.h"
#include "DataManip.h"
#include "Model.h"
#include "StandardNN.h"

#include <algorithm>
#include <cctype>
#include <charconv>
#include <cmath>
#include <cstdio>
#include <exception>
#include <filesystem>
#include <format>
#include <iostream>
#include <numeric>
#include <optional>
#include <random>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>

#ifdef _WIN32
#include "LetterPad.h"
#include <io.h>
#else
#include <unistd.h>
#endif

namespace
{
    struct TrainingOptions
    {
        std::size_t epochs = 0;
        std::size_t batchSize = 0;
        float learningRate = 0.0f;
        std::optional<std::filesystem::path> savePath;
    };

    struct NetworkOptions
    {
        std::optional<std::size_t> cnnBlocks;
        std::optional<std::size_t> lettersWidth;
        std::optional<ReluCnnPreset> reluCNN;
        std::optional<int> classifications;
    };

    bool parseNumber(std::string_view text, auto& value)
    {
        const char* end = text.data() + text.size();
        const auto result = std::from_chars(text.data(), end, value);
        return result.ec == std::errc{} && result.ptr == end;
    }

    bool interactiveInput()
    {
#ifdef _WIN32
        return _isatty(_fileno(stdin)) != 0;
#else
        return isatty(fileno(stdin)) != 0;
#endif
    }

    std::filesystem::path modelPath(std::string_view name)
    {
        if (name.ends_with(".bin"))
            name.remove_suffix(4);
        if (name.empty() || name.find_first_not_of(
                "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_") != std::string_view::npos)
            throw std::invalid_argument("Use a model name with only letters, digits, hyphens or underscores.");
        return std::filesystem::path(EMNIST_MODEL_DIR) / (std::string(name) + ".bin");
    }

    std::filesystem::path modelSavePath(std::string_view name)
    {
        const auto path = modelPath(name);
        auto stem = path.stem().string();
        for (char& c : stem)
            c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        if (stem == "compact")
            throw std::invalid_argument("compact is the bundled baseline. Choose another name, such as compact-v2.");
        return path;
    }

    void printSize(const char* name, const DataManip& data)
    {
        std::cout << name << ": " << data.examples().size() << " examples";
        if (!data.labels().empty())
            std::cout << ", " << data.labels().size() << " labels";
        std::cout << '\n';
    }

    std::optional<ConvNN> makeCNN(const NetworkOptions& options)
    {
        if (options.reluCNN)
            return ConvNN(options.reluCNN->convolution());
        if (options.lettersWidth)
            return ConvNN(ConvNN::lettersConfig());
        if (options.cnnBlocks)
            return ConvNN(*options.cnnBlocks);
        return std::nullopt;
    }

    StandardNN makeClassifier(std::size_t inputSize, const NetworkOptions& options)
    {
        if (options.reluCNN)
            return StandardNN(options.reluCNN->classifier(inputSize, options.classifications.value_or(26)));
        if (options.lettersWidth)
            return StandardNN(StandardNN::lettersConfig(inputSize, *options.lettersWidth,
                                                        options.classifications.value_or(26)));
        return StandardNN(StandardNN::Config{
            .inputSize = inputSize,
            .neurons = {128, 64, 32},
            .activations = {"relu", "relu", "relu"},
            .classifications = options.classifications.value_or(26),
            .finalActivation = "softmax"
        });
    }

    void previewNetwork(const DataManip& data, const NetworkOptions& options)
    {
        std::span<const float> input = data.examples().front();
        std::vector<float> features;
        if (const auto cnn = makeCNN(options))
        {
            features = cnn->forward(input);
            input = features;
            std::cout << "CNN output for the first example: " << features.size() << " features.\n";
        }
        if (options.classifications || options.lettersWidth || options.reluCNN)
        {
            const auto network = makeClassifier(input.size(), options);
            const auto probabilities = network.forward(input);
            const auto best = std::max_element(probabilities.begin(), probabilities.end());
            std::cout << "Untrained StandardNN: " << probabilities.size() << " classes, highest score at class "
                      << (best - probabilities.begin()) << " (" << *best << ").\n";
        }
    }

    Backprop makeTrainer(Model& model, float learningRate = 0.01f)
    {
        return model.cnn ? Backprop(*model.cnn, model.classifier, learningRate)
                         : Backprop(model.classifier, learningRate);
    }

    void evaluateModel(Model& model, const DataManip& data)
    {
        std::cout << std::format("Loaded model | {} CNN blocks | {} dense layers | {} classes\n",
                                 model.cnn ? model.cnn->blockCount() : 0, model.classifier.layerCount(),
                                 model.classifier.outputSize());
        if (!data.labels().empty())
        {
            const auto metrics = makeTrainer(model).evaluate(data);
            std::cout << std::format("Evaluation | {} examples | Accuracy: {:.2f}% | Loss: {:.4f}\n",
                                     data.examples().size(), 100 * metrics.accuracy, metrics.loss);
            return;
        }
        for (std::size_t i = 0; i < data.examples().size(); ++i)
        {
            const auto scores = model.predict(data.examples()[i]);
            const auto best = std::max_element(scores.begin(), scores.end());
            const auto index = best - scores.begin();
            std::cout << "Example " << i + 1 << " | Label " << index + model.labelOffset;
            if (scores.size() == 26 && model.labelOffset == 1)
                std::cout << " (" << static_cast<char>('A' + index) << ')';
            std::cout << " | Score " << *best << '\n';
        }
    }

    void trainNetwork(DataManip& training, const DataManip* validation, const NetworkOptions& network,
                      const TrainingOptions& options)
    {
        auto convolution = makeCNN(network);
        const auto inputs = convolution ? convolution->outputSize() : DataManip::pixelsPerImage;
        Model model{std::move(convolution), makeClassifier(inputs, network)};
        const auto& cnn = model.cnn;
        const auto& classifier = model.classifier;
        auto trainer = makeTrainer(model, options.learningRate);

        const bool hasValidation = validation && !validation->examples().empty();
        const bool promptToSave = !options.savePath && interactiveInput();
        std::optional<Model> bestModel;
        if (network.reluCNN)
            std::cout << std::format("CNN | {} + {} filters | {} features | {} hidden neurons\n",
                                     cnn->block(0).outputChannels, cnn->block(1).outputChannels,
                                     cnn->outputSize(), classifier.layer(0).outputSize);
        else if (network.lettersWidth)
            std::cout << std::format("Letters CNN | 7 conv, 2 pool | {} features | {} hidden neurons\n",
                                     cnn->outputSize(), *network.lettersWidth);
        else if (network.cnnBlocks)
            std::cout << std::format("CNN ({} block{}) + ", *network.cnnBlocks, *network.cnnBlocks == 1 ? "" : "s");
        std::cout << std::format("StandardNN | {} classes | Batch {} | Learning rate {}\n",
                                 classifier.outputSize(), options.batchSize, options.learningRate);
        const auto exampleCount = [](const DataManip& data)
        {
            const auto count = data.examples().size();
            return std::format("{} example{}", count, count == 1 ? "" : "s");
        };
        std::cout << "Training: " << exampleCount(training);
        if (hasValidation)
            std::cout << " | Validation: " << exampleCount(*validation);

        const std::string header = hasValidation
            ? "    Epoch   Train acc    Val acc   Val change   Train loss   Val loss"
            : "    Epoch   Train acc   Train change   Train loss";
        std::cout << "\n\n" << header << '\n' << std::string(header.size(), '-') << std::endl;

        double previousAccuracy = 0.0;
        double bestAccuracy = -1.0;
        std::size_t bestEpoch = 0;
        Backprop::ConfusionMatrix confusion;
        std::mt19937 rng(42);
        for (std::size_t epoch = 0; epoch < options.epochs; ++epoch)
        {
            training.shuffle(rng);
            const auto train = trainer.trainEpoch(training, options.batchSize);
            const bool reportLetters = (network.lettersWidth || network.reluCNN) && classifier.outputSize() == 26 &&
                                       epoch + 1 == options.epochs;
            const auto valid = hasValidation ? trainer.evaluate(*validation, reportLetters ? &confusion : nullptr)
                                             : Backprop::Metrics{};
            const double accuracy = hasValidation ? valid.accuracy : train.accuracy;
            if (accuracy > bestAccuracy)
            {
                bestAccuracy = accuracy;
                bestEpoch = epoch + 1;
                if (hasValidation && (options.savePath || promptToSave))
                    bestModel = model;
            }

            const auto progress = std::format("{}/{}", epoch + 1, options.epochs);
            const auto change = epoch == 0 ? "-" : std::format("{:+.2f} pp", 100 * (accuracy - previousAccuracy));
            previousAccuracy = accuracy;

            std::cout << std::format("{:>9}   {:>8.2f}%", progress, 100 * train.accuracy);
            if (hasValidation)
                std::cout << std::format("   {:>7.2f}%   {:>10}", 100 * valid.accuracy, change);
            else
                std::cout << std::format("   {:>12}", change);
            std::cout << std::format("   {:>10.4f}", train.loss);
            if (hasValidation)
                std::cout << std::format("   {:>8.4f}", valid.loss);
            std::cout << std::endl;
        }
        std::cout << std::format("\nBest {} accuracy: {:.2f}% (epoch {})\n",
                                 hasValidation ? "validation" : "training", 100 * bestAccuracy, bestEpoch);
        if (!confusion.empty())
        {
            constexpr auto i = 'I' - 'A';
            constexpr auto l = 'L' - 'A';
            const auto total = [](const auto& row)
            {
                return std::accumulate(row.begin(), row.end(), std::size_t{0});
            };
            std::cout << std::format("Final validation | I as L: {}/{} | L as I: {}/{}\n",
                                     confusion[i][l], total(confusion[i]), confusion[l][i], total(confusion[l]));
        }

        const auto savedEpoch = hasValidation ? bestEpoch : options.epochs;
        auto savePath = options.savePath;
        while (promptToSave && !savePath)
        {
            std::cout << "Save " << (hasValidation ? "best validation" : "final") << " model (epoch "
                      << savedEpoch << ")? Enter a name to save or replace, or press Enter to skip: ";
            std::string name;
            if (!std::getline(std::cin, name) || name.empty())
                return;
            try
            {
                savePath = modelSavePath(name);
            }
            catch (const std::invalid_argument& error)
            {
                std::cerr << error.what() << '\n';
            }
        }
        if (savePath)
        {
            const auto& selected = bestModel ? *bestModel : model;
            selected.save(*savePath);
            std::cout << "Saved epoch " << savedEpoch << " to " << savePath->string() << '\n';
        }
    }

    constexpr std::size_t defaultExampleCount = 256;

    DataSplit defaultData()
    {
        // Visual Studio can launch the executable from the build directory without arguments.
        const std::filesystem::path dataDir = EMNIST_DATA_DIR;
        const auto images = dataDir / "emnist-letters-train-images-idx3-ubyte";
        const auto labels = dataDir / "emnist-letters-train-labels-idx1-ubyte";
        return DataManip(images, labels, defaultExampleCount).split(0.90, 0.10);
    }

    void evaluateDefaultData(const std::filesystem::path& path)
    {
        auto model = Model::load(path);
        std::cout << "Using the default validation split of the EMNIST Letters training data.\n";
        evaluateModel(model, defaultData().validation);
    }

    std::vector<std::filesystem::path> savedModels()
    {
        std::vector<std::filesystem::path> files;
        if (std::filesystem::is_directory(EMNIST_MODEL_DIR))
        {
            for (const auto& entry : std::filesystem::directory_iterator(EMNIST_MODEL_DIR))
                if (entry.is_regular_file() && entry.path().extension() == ".bin")
                    files.push_back(entry.path());
            std::ranges::sort(files);
        }
        return files;
    }

#ifdef _WIN32
    void drawLetters(const std::vector<std::filesystem::path>& files, std::string_view name = {})
    {
        if (files.empty())
            throw std::runtime_error("Save a model or place an EMNIST Letters .bin file in the models folder first.");
        auto initial = name.empty() ? modelPath("compact") : modelPath(name);
        if (name.empty() && !std::filesystem::exists(initial))
            initial = files.front();
        runLetterPad(files, initial);
    }
#endif

    void runDefault()
    {
        if (interactiveInput())
        {
            const auto files = savedModels();
            if (!files.empty())
            {
                std::cout << "Saved models:\n";
                for (const auto& file : files)
                    std::cout << "  " << file.stem().string() << '\n';
#ifdef _WIN32
                std::cout << "Type /draw to open the letter pad.\n";
#endif
                std::cout << "Enter a model name to evaluate, or press Enter to train from scratch"
                          << " with the current settings (" << defaultExampleCount << " examples): ";
                std::string name;
                if (std::getline(std::cin, name) && !name.empty())
                {
#ifdef _WIN32
                    if (name == "/draw")
                    {
                        drawLetters(files);
                        return;
                    }
#endif
                    evaluateDefaultData(modelPath(name));
                    return;
                }
            }
        }
        auto datasets = defaultData();
        const TrainingOptions options{.epochs = 10, .batchSize = 16, .learningRate = 0.02f};
        const NetworkOptions network{.reluCNN = compactCNN};
        trainNetwork(datasets.training, &datasets.validation, network, options);
    }
}

static int runWithArguments(int argc, char* argv[])
{
#ifdef _WIN32
    if (std::string_view(argv[1]) == "--draw")
    {
        if (argc > 3)
            throw std::invalid_argument("Use --draw with an optional model name.");
        drawLetters(savedModels(), argc == 3 ? argv[2] : "");
        return 0;
    }
#endif
    int argumentCount = argc;
    std::optional<std::filesystem::path> savePath;
    std::optional<std::filesystem::path> loadPath;
    if (argumentCount >= 3)
    {
        const std::string_view action = argv[argumentCount - 2];
        if (action == "--save" || action == "--load")
        {
            if (action == "--save")
                savePath = modelSavePath(argv[argumentCount - 1]);
            else
                loadPath = modelPath(argv[argumentCount - 1]);
            argumentCount -= 2;
        }
    }
    if (loadPath && argumentCount == 1)
    {
        evaluateDefaultData(*loadPath);
        return 0;
    }
    std::optional<TrainingOptions> training;
    if (argumentCount >= 5 && std::string_view(argv[argumentCount - 4]) == "--train")
    {
        TrainingOptions options;
        if (!parseNumber(argv[argumentCount - 3], options.epochs) || options.epochs == 0 ||
            !parseNumber(argv[argumentCount - 2], options.batchSize) || options.batchSize == 0 ||
            !parseNumber(argv[argumentCount - 1], options.learningRate) ||
            !std::isfinite(options.learningRate) || options.learningRate <= 0.0f)
        {
            std::cerr << "Use --train with positive epochs, batch size and learning rate.\n";
            return 1;
        }
        options.savePath = savePath;
        training = options;
        argumentCount -= 4;
    }
    if (savePath && !training)
    {
        std::cerr << "Use --save name after --train.\n";
        return 1;
    }
    NetworkOptions network;
    if (argumentCount >= 3 && std::string_view(argv[argumentCount - 2]) == "--classify")
    {
        int classes = 0;
        if (!parseNumber(argv[argumentCount - 1], classes) || classes <= 0)
        {
            std::cerr << "Class count must be a positive integer.\n";
            return 1;
        }
        network.classifications = classes;
        argumentCount -= 2;
    }

    std::size_t hiddenWidth = StandardNN::lettersHiddenWidth;
    const bool customWidth = argumentCount >= 3 && std::string_view(argv[argumentCount - 2]) == "--hidden";
    if (customWidth)
    {
        if (!parseNumber(argv[argumentCount - 1], hiddenWidth) || hiddenWidth == 0)
        {
            std::cerr << "Hidden width must be a positive integer.\n";
            return 1;
        }
        argumentCount -= 2;
    }
    if (argumentCount >= 3 && std::string_view(argv[argumentCount - 2]) == "--cnn")
    {
        std::size_t blocks = 0;
        const std::string_view model = argv[argumentCount - 1];
        const bool numeric = parseNumber(model, blocks);
        if (model == "compact" || (numeric && blocks == 2))
            network.reluCNN = compactCNN;
        else if (model == "wide")
            network.reluCNN = wideCNN;
        else if (model == "letters")
            network.lettersWidth = hiddenWidth;
        else if (numeric && blocks > 0)
            network.cnnBlocks = blocks;
        else
        {
            std::cerr << "Use --cnn compact, wide, letters, or a positive block count.\n";
            return 1;
        }
        argumentCount -= 2;
    }
    if (customWidth && !network.lettersWidth)
    {
        std::cerr << "Use --hidden with --cnn letters.\n";
        return 1;
    }

    const bool shuffle = argumentCount > 1 && std::string_view(argv[argumentCount - 1]) == "--shuffle";
    if (shuffle)
        --argumentCount;
    if (argumentCount < 3 || argumentCount > 6)
    {
        std::cerr << "Usage: CMakeTarget <image-file> [label-file] <example-count> "
                     "[training-fraction validation-fraction] [--shuffle] [--cnn compact|wide|letters|blocks] [--hidden width] "
                     "[--classify classes] [--train epochs batch-size learning-rate [--save name]]\n"
                     "       CMakeTarget [<image-file> [label-file] <example-count> "
                     "[training-fraction validation-fraction]] --load name\n"
#ifdef _WIN32
                     "       CMakeTarget --draw [model-name]\n"
#endif
                     "The default CNN is compact. Use --cnn 2 as an alias for --cnn compact.\n";
        return 1;
    }

    const bool split = argumentCount >= 5;
    const bool paired = argumentCount == 4 || argumentCount == 6;
    if (training && !paired)
    {
        std::cerr << "Training requires an image file and a matching label file.\n";
        return 1;
    }
    const int countIndex = paired ? 3 : 2;
    std::size_t count = 0;
    if (!parseNumber(argv[countIndex], count))
    {
        std::cerr << "Example count must be a non-negative integer.\n";
        return 1;
    }
    const bool preview = network.cnnBlocks || network.lettersWidth || network.reluCNN || network.classifications;
    if (loadPath && (preview || training))
    {
        std::cerr << "A saved model supplies its architecture. Use --load without training or model options.\n";
        return 1;
    }
    if ((training || preview || loadPath) && count == 0)
    {
        std::cerr << "The network needs at least one example.\n";
        return 1;
    }

    double trainingFraction = 0.0;
    double validationFraction = 0.0;
    if (split && (!parseNumber(argv[countIndex + 1], trainingFraction) ||
                  !parseNumber(argv[countIndex + 2], validationFraction)))
    {
        std::cerr << "Provide both training and validation fractions as decimals.\n";
        return 1;
    }

    std::optional<Model> model;
    if (loadPath)
        model = Model::load(*loadPath);
    const int classes = model ? static_cast<int>(model->classifier.outputSize()) : 26;
    const int offset = model ? model->labelOffset : 1;
    DataManip data = paired ? DataManip(argv[1], argv[2], count, classes, offset) : DataManip(argv[1], count);
    if (shuffle)
    {
        std::mt19937 rng(std::random_device{}());
        data.shuffle(rng);
    }

    if (split)
    {
        auto datasets = std::move(data).split(trainingFraction, validationFraction);
        if (model)
        {
            if (datasets.validation.examples().empty())
                throw std::invalid_argument("The validation split needs at least one example.");
            evaluateModel(*model, datasets.validation);
            return 0;
        }
        if (training)
        {
            trainNetwork(datasets.training, &datasets.validation, network, *training);
            return 0;
        }
        printSize("Training", datasets.training);
        printSize("Validation", datasets.validation);
        if (preview)
            previewNetwork(datasets.training.examples().empty() ? datasets.validation : datasets.training,
                           network);
        return 0;
    }

    if (model)
    {
        evaluateModel(*model, data);
        return 0;
    }
    if (training)
    {
        trainNetwork(data, nullptr, network, *training);
        return 0;
    }

    const auto& examples = data.examples();
    std::cout << "Loaded " << examples.size() << " examples with "
              << DataManip::pixelsPerImage << " pixels each.\n";
    if (paired)
    {
        std::cout << "Loaded " << data.labels().size() << " labels.\n";
        if (!data.labels().empty())
            std::cout << "First target: " << data.labels().front() << '\n';
    }
    if (preview)
        previewNetwork(data, network);
    return 0;
}

int main(int argc, char* argv[])
{
    try
    {
        if (argc == 1)
        {
            runDefault();
            return 0;
        }
        return runWithArguments(argc, argv);
    }
    catch (const std::exception& error)
    {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
