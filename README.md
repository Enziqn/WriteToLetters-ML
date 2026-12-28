# WriteToLetters-ML

I built this small C++20 demo to turn hand-drawn letters into text. Draw a letter, press **Enter**, and the program prints its best guess in the console.

I implemented the neural network and backpropagation from scratch in C++ using calculus and linear algebra.

![The letter pad showing a hand-drawn L on a 28 × 28 grid with the compact model selected](docs/letter-pad.png)

## How to use it

The [pretrained model](models/compact.bin) runs without the dataset. On Windows, install Git and Visual Studio 2022 with **Desktop development with C++**, CMake, and Ninja. Open x64 Developer PowerShell in the folder where you want to keep the project.

```powershell
git clone https://github.com/Enziqn/WriteToLetters-ML.git
cd WriteToLetters-ML

cmake --preset x64-release
cmake --build out/build/x64-release
ctest --test-dir out/build/x64-release --output-on-failure
.\out\build\x64-release\CMakeTarget.exe --draw compact
```

In Visual Studio, select `CMakeTarget.exe`, press **F5**, and type `/draw`.

Draw with the left mouse button. **Enter** adds the letter and clears the grid. **Space** separates words, **.** adds a period, **Backspace** undoes the last character, and **Esc** clears the drawing.

## How it works

The [letter pad](src/LetterCanvas.cpp) centers each drawing and scales it to 28 × 28 pixels. A convolutional neural network (CNN) extracts features from the strokes. A fully connected network uses those features to score each letter. Softmax converts the scores to probabilities.

EMNIST Letters combines upper and lowercase, so the console prints **A–Z**. The model often mixes up **I** and **L**.

## Train your own model

Try `--cnn compact`, `--cnn wide`, or `--cnn letters --hidden 128`. To change the architecture, edit the C++ configuration and rebuild.

- [CNN blocks](include/ConvNN.h) let you choose the filters, pooling, activation, batch normalization, and dropout.
- [Dense layers](include/StandardNN.h) let you set the number of hidden layers, their widths, and activations.

Download the [EMNIST binary archive](https://www.nist.gov/itl/products-and-services/emnist-dataset). Unzip it and decompress the two `emnist-letters-train-*.gz` files into `data/`.

```powershell
$app = '.\out\build\x64-release\CMakeTarget.exe'
$images = '.\data\emnist-letters-train-images-idx3-ubyte'
$labels = '.\data\emnist-letters-train-labels-idx1-ubyte'

& $app $images $labels 4096 0.90 0.10 --cnn compact --train 10 16 0.02 --save compact-v2
& $app $images $labels 4096 0.90 0.10 --load compact-v2
& $app --draw compact-v2
```

`0.90 0.10` splits 4,096 images into 3,686 for training and 410 for validation. `--train 10 16 0.02` sets 10 epochs, a batch size of 16, and a learning rate of 0.02.

The program saves the model with the highest validation accuracy. `models/compact-v2.bin` stores the architecture, weights, biases, and normalization statistics. Use `--load` to evaluate it or `--draw` to write with it.

## Compact baseline

I trained the [compact model](include/ModelPresets.h) with the settings above. It uses two convolution blocks with 16 and 32 filters, ReLU, and 2 × 2 max pooling. The classifier has 64 hidden neurons and 26 Softmax outputs.

I chose the compact model because it got five more letters right than the wide model on the same 410 validation images and used about a quarter as many multiply-add operations per image.

| Evaluation | Accuracy | Correct predictions |
| --- | ---: | ---: |
| Best validation result, epoch 8 | 84.39% | 346 / 410 |
| Official EMNIST Letters test set | **82.44%** | 17,148 / 20,800 |

**Note:** Running `--load compact` alone evaluates 26 images the bundled model already trained on. The 82.44% result comes from the separate test set.

To check the test result, decompress the two `emnist-letters-test-*.gz` files into `data/` and run this command.

```powershell
& $app .\data\emnist-letters-test-images-idx3-ubyte .\data\emnist-letters-test-labels-idx1-ubyte 20800 --load compact
```

Dataset reference - Cohen, Afshar, Tapson, and van Schaik (2017), [EMNIST: an extension of MNIST to handwritten letters](https://arxiv.org/abs/1702.05373).

## License

[MIT License](LICENSE)
