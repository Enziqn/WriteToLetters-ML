# EMNIST Letters project handoff

## Goal and current status

Build a C++20 pipeline that learns to classify handwritten letters from 28 × 28 grayscale images. EMNIST Letters combines uppercase and lowercase forms into 26 classes. The project implements data loading, convolution, dense layers, backpropagation, and evaluation directly in C++.

The current goal is **90% validation accuracy with the compact CNN**. The best measured result for that model is **84.39%** on 410 validation images. The official test set is still pending. The compact model is the default because it performed competitively with the wider model at about one quarter of the computation.

## Run the project

Open the project folder in Visual Studio Community 2022 and select `CMakeTarget.exe` as the startup target. Use x64 Release for training. F5 with no arguments uses the first 256 examples, with 230 for training and 26 for validation. If saved models are available, type `/draw` to open the letter pad, enter a name to evaluate one on those 26 examples, or press Enter to train the compact CNN from scratch.

For a terminal build, use an x64 Visual Studio Developer PowerShell from the project root. The Windows presets use MSVC and Ninja.

```powershell
cmake --preset x64-release
cmake --build out/build/x64-release
ctest --test-dir out/build/x64-release --output-on-failure
```

For Debug, replace `x64-release` with `x64-debug` in all three commands. CMake builds the `EMNISTCore` library, the `CMakeTarget` application, and the `BackpropTests` regression executable.

### Reproduce the 4,096-image comparison

Run these commands from the project root. The first uses the compact model and the second uses the wider model.

```powershell
$images = '.\data\emnist-letters-train-images-idx3-ubyte'
$labels = '.\data\emnist-letters-train-labels-idx1-ubyte'
$app = '.\out\build\x64-release\CMakeTarget.exe'

& $app $images $labels 4096 0.90 0.10 --cnn compact --train 10 16 0.02
& $app $images $labels 4096 0.90 0.10 --cnn wide --train 10 16 0.02
```

- `4096` selects the first 4,096 records. The fractions assign 3,686 to training and 410 to validation. The training count rounds to the nearest integer.
- `--train 10 16 0.02` sets epochs, batch size, and learning rate. With no `--train` flag, a model selection gives an untrained preview of the first example.
- `--cnn 2` and `--cnn compact` select the same model. Omit `--cnn` during training to use the dense network directly on pixels. For the seven-layer model, use `--cnn letters --hidden 256`.
- The CLI reads options in the order `--shuffle`, `--cnn`, `--hidden`, `--classify`, `--train`, `--save`. The Letters default is 26 classes. The `--hidden` override applies to `--cnn letters`.
- The comparison uses a fixed split. Each epoch shuffles the training partition with a generator seeded at 42. Adding `--shuffle` randomizes the order before splitting with `std::random_device`, so the validation examples can change between runs.

### Save and reuse a model

After interactive training, enter a name to save or press Enter to skip. For unattended runs, add `--save name` after the training settings. Each run writes at most one file, `models/<name>.bin`, after training finishes. Debug and Release share the folder. Git tracks the bundled baseline at `models/compact.bin` and ignores locally trained models. The program reserves the name `compact` for the baseline. Reusing another name replaces that local file.

The program keeps the first epoch with the highest validation accuracy in memory. With no validation examples, it saves the final epoch. The versioned binary file includes the full architecture, label offset, weights, biases, and batch normalization scales and running statistics.

Use the PowerShell variables from the comparison above. The first command trains and saves. The second evaluates the saved model on the same 410 validation examples. The third predicts letters for three images.

```powershell
& $app $images $labels 4096 0.90 0.10 --cnn compact --train 10 16 0.02 --save compact-v2
& $app $images $labels 4096 0.90 0.10 --load compact-v2
& $app $images 3 --load compact-v2
```

With a labeled pair and no split fractions, `--load` evaluates all requested examples. With only `--load compact`, it uses the default 26-example validation partition. To measure performance on the official test set, pass the extracted test images and labels without split fractions.

### Draw a sentence on Windows

The bundled `models/compact.bin` works without the dataset. To use another EMNIST Letters model, place its `.bin` file in `models/`. The pad expects 26 classes and an IDX label offset of 1. Use F5 and type `/draw`, or start the pad from the project folder in PowerShell.

```powershell
.\out\build\x64-release\CMakeTarget.exe --draw compact
```

The model picker lets you switch between files while keeping the sentence. Draw one letter with the left mouse button on the enlarged 28 × 28 grid. Press **Enter** to append the predicted letter to the console and clear the canvas. EMNIST Letters combines uppercase and lowercase, so the pad prints A–Z. The console shows the shortcuts. Use **Space** between words, **.** for a period, **Backspace** to undo the last character, and **Esc** to clear the drawing. Close the window to finish.

## Implementation map

| Files | What they do |
|---|---|
| [DataManip.cpp](DataManip.cpp) and [DataManip.h](DataManip.h) | Read uncompressed IDX image and label files in binary mode. Check headers, dimensions, counts, file lengths, and label ranges. Transpose the raw images to correct orientation, normalize pixels to `[0, 1]`, and map file labels 1–26 to targets 0–25. Store one 784-float row per image. Shuffle and split images with their labels. |
| [EMNIST Project.cpp](EMNIST%20Project.cpp) and [EMNIST Project.h](EMNIST%20Project.h) | Select the model, parse arguments, run training or a preview, and print a table of epoch metrics. The header defines the compact and wide presets. `defaultData()` and `runDefault()` control the F5 run. |
| [LetterPad.cpp](LetterPad.cpp) and [LetterCanvas.cpp](LetterCanvas.cpp) | The Windows window handles mouse strokes, model selection and console output. The canvas centers the ink, preserves the aspect ratio and averages coverage into an upright 28 × 28 input for `Model::predict`. |
| [ConvNN.cpp](ConvNN.cpp) and [ConvTraining.cpp](ConvTraining.cpp) | Apply 3 × 3 convolutions with stride 1 and one pixel of zero padding. Each block can use batch normalization, an activation, spatial dropout, and max pooling. A pooling size of 0 skips pooling. The final maps are flat in channel, row, column order. |
| [StandardNN.cpp](StandardNN.cpp) and [Activation.cpp](Activation.cpp) | Build dense layers from a configuration struct. Hidden widths and activations correspond by index. Support ReLU, leaky ReLU, GELU, sigmoid, tanh, linear, and output Softmax. Dense dropout applies to hidden layers during training. |
| [LayerData.h](LayerData.h) and [Backprop.cpp](Backprop.cpp) | Keep forward-pass values and pooling indices for gradients. Expose writable parameter views. Compute softmax cross-entropy from logits, average gradients across a mini-batch, and apply SGD after checking updates are finite. Mean squared error is available through the C++ API. Evaluation uses running batch statistics with dropout disabled. |
| [Model.cpp](Model.cpp) and [Model.h](Model.h) | Save and reconstruct the optional CNN and dense classifier. Check the file version, architecture, parameter sizes and values before returning a model. |
| [BackpropTests.cpp](BackpropTests.cpp) | Check model dimensions, Softmax probabilities, numerical gradients, batch normalization, dropout, and whether one training step lowers loss. Verify exact predictions after reloading and reject truncated files. The CTest name is `BackpropGradients`. |

The `data/` directory contains the 124,800-image EMNIST Letters training pair. The original archive at `%USERPROFILE%\OneDrive\Documents\EMNIST Project\gzip.zip` also contains the official test pair under `gzip/`. Each member is itself gzip-compressed. Extract and decompress the files before passing their paths to `DataManip`.

## Models and results

| Model | Architecture | Approximate multiply-accumulates per image |
|---|---|---:|
| Compact | 16 and 32 ReLU filters, each followed by 2 × 2 max pooling. Flatten 7 × 7 × 32 to 1,568 features, then 64 ReLU neurons and 26 Softmax outputs. | 1,118,080 |
| Wide | 32 and 64 filters with the same pooling. Flatten to 3,136 features, then 128 ReLU neurons and 26 Softmax outputs. | 4,243,200 |
| Letters | Seven batch-normalized GELU convolutions in groups of 3, 2, and 2 with 32, 64, and 128 filters. Pool after convolutions 3 and 5. Apply 10% and 15% spatial dropout after convolutions 5 and 7. Flatten to 6,272 features, then 256 GELU neurons by default, 35% dropout, and 26 Softmax outputs. | 37,964,800 |

The operation counts cover convolution and dense layers. The table below records local validation runs with 10 epochs, batches of 16, and a learning rate of 0.02.

| Run | Training / validation | Best validation | Final validation | Final training |
|---|---:|---:|---:|---:|
| Compact, F5 default | 230 / 26 | 42.31% at epoch 6 | 23.08% | 73.48% |
| Compact, larger run | 3,686 / 410 | 84.39% at epoch 8 | 82.20% | 92.13% |
| Wide, larger run | 3,686 / 410 | 83.17% at epoch 8 | 82.68% | 95.23% |
| Seven-layer Letters, earlier F5 default | 230 / 26 | 42.31% at epoch 4 | 38.46% | 96.52% |

The compact F5 result of 42.31% represents 11 correct predictions out of 26. Each image changes the score by about 3.85 percentage points. The larger comparison is more informative. The wide model finished two correct predictions ahead while using about 3.8 times as many operations.

Training accuracy averages predictions made during the epoch as weights change. Validation accuracy uses the weights at the end of that epoch. The summary reports the best epoch, while the I/L confusion counts come from the final epoch.

## What worked and what needed correction

- Both x64 builds passed CTest. The no-argument Release run and `--cnn 2` produced identical epoch results. The larger compact run reproduced its 84.39% peak.
- The original program printed usage and exited when Visual Studio launched it without arguments. The default run now locates the project data folder through CMake's `EMNIST_DATA_DIR` definition.
- The original `--cnn 2` path built an 8/16-filter model. It now selects the same 16/32-filter preset as F5.
- A finite-difference test perturbed a weight enough to change the winning pixel in a max-pooling window. The regression suite now checks pooling separately from normalization and dropout. It replays the same dropout masks for each numerical comparison. Dense sums use double precision to reduce rounding error.
- The larger runs fell short of 90%. Both models peaked at epoch 8 and lost validation accuracy by epoch 10. Each confused I and L on 9 of the 29 validation examples with those labels. The compact model predicted 7 of 17 I examples as L and 2 of 12 L examples as I.

## Next tests and improvements

1. **Evaluate the saved model.** Use `--load` with the official test pair after selecting the best model on the validation set.
2. **Make comparisons reproducible.** Add a configurable seed for the initial split and keep a fixed, class-balanced validation set. Record the split, seed, model, and training settings together. Compare both presets on a larger sample and repeat across several initialization seeds.
3. **Investigate the validation gap.** Start with the compact model and compare the current learning rate against a lower rate or a decay schedule. Track best validation loss and accuracy together. Test early stopping or modest training-only image augmentation one change at a time.
4. **Inspect classification errors.** Use `Backprop::evaluate(data, &confusion)` to inspect the full matrix. Rows are true classes and columns are predictions. Render misclassified images, especially I/L pairs, and check whether orientation or handwriting ambiguity explains the errors.
5. **Extend regression coverage.** Add small IDX fixtures for transposition, label offsets, truncated files, and paired shuffling. Check that a partial final batch is weighted correctly and that evaluation leaves weights and running statistics untouched.
