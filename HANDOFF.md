# Working on WriteToLetters-ML

If you want to try the demo, start with the [README](README.md). If you want to change it, pick a feature below and run the tests before you start.

## Get a working build

Open an x64 Developer PowerShell for Visual Studio 2022 in the project folder.

```powershell
cmake --preset x64-release
cmake --build out/build/x64-release
ctest --test-dir out/build/x64-release --output-on-failure
.\out\build\x64-release\CMakeTarget.exe --draw compact
```

The tests and letter pad work with a fresh checkout. You only need the [EMNIST files](README.md#train-your-own-model) for training and evaluation. For debugging, replace `x64-release` with `x64-debug` in all four commands.

The [test suite](tests/BackpropTests.cpp) checks gradients, model dimensions, saved predictions, and drawing orientation. CTest lists it as `BackpropGradients`.

Try drawing an **L** and pressing **Enter**. The console should print one letter and the grid should clear. Press Enter again on the empty grid. The sentence should stay the same.

## Where to start

| What you want to change | Where to look |
| --- | --- |
| Keyboard shortcuts, model picker, or console output | [LetterPad.cpp](src/LetterPad.cpp) handles the Windows events. Start with `act()` for what happens after a key press. |
| Brush size or how a drawing fits the grid | [LetterCanvas.cpp](src/LetterCanvas.cpp) turns strokes into an upright 28 × 28 image. The grid lines stay out of the input. |
| Data loading or splits | [DataManip.cpp](src/DataManip.cpp) transposes the raw EMNIST images, scales pixels to 0–1, and maps labels 1–26 to indices 0–25. |
| Network architecture | [ModelPresets.h](include/ModelPresets.h) defines compact and wide. For `--cnn letters`, see `lettersConfig()` in [ConvNN.cpp](src/ConvNN.cpp) and [StandardNN.cpp](src/StandardNN.cpp). |
| Training or evaluation | [main.cpp](src/main.cpp) picks the model and runs each epoch. [Backprop.cpp](src/Backprop.cpp) computes gradients, updates weights, and scores predictions. |
| Saving and loading | [Model.cpp](src/Model.cpp) stores the architecture and learned values. The order of its activation table determines the IDs in saved files. |

## Compare a change with the baseline

The bundled [compact model](models/compact.bin) reached **84.39%** on 410 validation images at epoch 8. It scored **82.44%** on the 20,800 official test images. The [README](README.md#compact-baseline) has the test command.

The example below compares the bundled model with a wider network. It uses the first 4,096 records. Leave out `--shuffle` to keep the same 410 validation images. The program shuffles the 3,686 training images each epoch using seed 42.

```powershell
$app = '.\out\build\x64-release\CMakeTarget.exe'
$images = '.\data\emnist-letters-train-images-idx3-ubyte'
$labels = '.\data\emnist-letters-train-labels-idx1-ubyte'

& $app $images $labels 4096 0.90 0.10 --load compact
& $app $images $labels 4096 0.90 0.10 --cnn wide --train 10 16 0.02 --save wide-trial
& $app $images $labels 4096 0.90 0.10 --load wide-trial
```

Both models peaked at epoch 8. The wide model got **83.17%** (341 of 410), five fewer correct predictions than compact.

The middle command saves the best validation epoch. Pick a fresh name for each run. Git tracks only `models/compact.bin` in the models folder.

**Watch out for the F5 shortcut.** Typing a model name at startup or running `--load compact` alone evaluates 26 images from the first 256 records. The bundled model trained on all 26, so use the explicit split above to compare results.

## Ideas for a first contribution

- **Make corrections easier.** The compact model confused I and L 371 times on the official test set. Try a shortcut that cycles through the last drawing’s top three predictions. Check that Backspace still removes the corrected letter.
- **Test the IDX reader.** Write a test that creates a tiny image and label pair with an off-center mark and a known letter. Check the orientation and label offset, then truncate the image file and verify that loading fails.
- **Improve the compact model.** The goal is 90% validation accuracy. Try one change at a time, such as lowering the learning rate. Record the best epoch, validation loss, and accuracy on the same split.

For a pull request, include the steps you ran and what changed. A screenshot helps with the letter pad. For a training change, include the command and both sets of results so someone else can repeat the comparison.
