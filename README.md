# Neural Network from Scratch in C++

A neural network written in standard C++17, with **no machine learning libraries**, that learns to recognize handwritten digits from the MNIST dataset.

CSE 3150 final project  Isabel Payares-Tenorio Fall 2026

## Results

| | Test accuracy (10,000 images) |
| --- | --- |
| Before training (random weights) | 14.05% |
| After 1 epoch | 95.27% |
| **After 5 epochs** | **97.28%** |

The project goal was 90%. Results are repeatable: fixed random seeds give the same numbers on any computer.

Example: the first test image, before and after training.

```
      -#*+:.
      %@@@@@########*:
      :=-=*%@%@@@@%@@+
           .: ::::.%@=
                  -@#.
                 .%@-
                 +@%:
                :@@:
                +@#
                #@:
               =@*
              -@%:
             .%@*
             #@%.
            .@@-
           .%@=
           +@@:
          :@@@:
          =@@%.
          =@#.
```

| | Network's guess |
| --- | --- |
| Untrained | 1 (18.7% sure) |
| Trained | **7 (99.9% sure)** |

## How it works

Each 28 × 28 image becomes a column of 784 numbers between 0.0 (white) and 1.0 (black), and passes through two layers:

```
784 pixels  →  128 hidden neurons (ReLU)  →  10 outputs (softmax, one per digit)
```

Each layer computes `output = activation(weights * input + biases)`. The digit with the highest probability is the network's guess.

**Training** repeats four steps for every picture:

1. **Guess:** the forward pass.
2. **Score the mistake:** cross-entropy loss, `-log(probability of the correct digit)`.
3. **Find who to blame:** backpropagation, which sends the error backward through the layers to get each weight's gradient.
4. **Adjust:** mini-batch gradient descent. After every 32 pictures, each weight moves a small step (learning rate 0.1) against its average gradient.

The training pictures are shuffled every epoch, and starting weights use Xavier initialization.

## Project structure

```
neural-net/
├── CMakeLists.txt              build instructions
├── include/                    class declarations (what each class can do)
│   ├── Matrix.h                2D grid of numbers with overloaded math operators
│   ├── Activations.h           sigmoid, ReLU, softmax, and their slopes
│   ├── MnistLoader.h           reads the MNIST image and label files
│   ├── Layer.h                 one layer: forward and backward pass
│   ├── Network.h               a list of layers: forward, predict, accuracy, backward
│   ├── Loss.h                  one-hot answers and cross-entropy loss
│   ├── Trainer.h               the training loop (mini-batch gradient descent)
│   └── ModelIO.h               saves and loads a trained network
├── src/                        class definitions (how each class does it)
│   └── main.cpp                the command-line program
├── tests/                      GoogleTest unit tests
└── scripts/download_mnist.ps1  downloads the dataset into ./data
```

## Requirements

- A C++17 compiler (developed with g++ 16 from MSYS2 UCRT64 on Windows)
- CMake 3.14 or newer
- git (CMake uses it to download GoogleTest on the first build)

## Getting started

**1. Download MNIST** (once) into a `data` folder:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\download_mnist.ps1
```

You can also download the four `.gz` files by hand from `https://ossci-datasets.s3.amazonaws.com/mnist/`, unzip them, and put them in `data/`.

**2. Build:**

```powershell
cmake -S . -B build
cmake --build build
```

**3. Run the tests:**

```powershell
cd build
ctest
cd ..
```

**4. Train a network** from the project folder (5 epochs, about 1–2 minutes each on a laptop). It's saved to `mnist.model`, so you only need to do this once:

```powershell
.\build\nn_app.exe train
```

## Usage

| Command | What it does |
| --- | --- |
| `nn_app train [epochs]` | Trains a new network (default 5 epochs) and saves it to `mnist.model` |
| `nn_app test` | Loads the saved network and measures its accuracy on the 10,000 test images |
| `nn_app predict <index>` | Shows test image `<index>` (0–9999), the network's confidence for each digit, and its guess |
| `nn_app mistakes [count]` | Shows test images the network got wrong (default 3) |
| `nn_app help` | Lists the commands |

Example:

```
> .\build\nn_app.exe predict 0
Confidence for each digit:
  0   0.0%
  ...
  7  ######################################## 99.9%   <- guess
  ...
Real digit: 7
Network's guess: 7  (correct!)
```

## Testing

58 unit tests cover every class. The most important are the **gradient checks**: for every weight and bias in a small network, they compare the gradient from backpropagation with a slow numerical estimate (nudge the weight up and down, and measure how the loss changes). If the two agree, backpropagation is correct. Both the ReLU and sigmoid versions pass.

Other tests cover:

- **Matrix math** against answers worked out by hand
- **The MNIST loader**, using tiny fake MNIST files built inside the tests, including missing, swapped, and mismatched files
- **Softmax** with huge scores (no overflow)
- **One step of gradient descent** lowering the loss
- **A full training run** on a small made-up task
- **Saving and loading,** which gives back exactly the same weights

## Design decisions

- **Readable over fast.** The code is written to match the math line by line, so each step can be traced by hand. Speed tricks that hide the math were left out on purpose.
- **One flat `std::vector` per matrix,** indexed with `row * cols + col`. Memory is managed automatically (RAII), so there's no `new` or `delete` anywhere.
- **Operator overloading,** so the code reads like the math: `weights * input + biases`.
- **Clear errors instead of silent bugs.** Shape mismatches, bad files, and out-of-range access all throw exceptions with helpful messages.
- **Plain-text model files.** A saved model can be opened and read. Numbers are written with 17 significant digits, so loading gives back exactly the same weights.
- **Fixed random seeds,** so every run is repeatable.

## Limitations and future work

- **Speed:** training processes one picture at a time. Processing a whole batch as one matrix multiplication would be much faster.
- **Validation set:** accuracy is checked on the test set after every epoch. A separate validation set (for example, 5,000 of the training images) would keep the test set untouched until the end.
- **Better training:** He initialization (designed for ReLU), momentum or Adam, and a learning rate that shrinks over time.
- **Drawing window:** a stretch goal from the proposal, where the user draws a digit with the mouse and sees the network's guess live.

## Milestones

Each milestone is tagged in git (`git tag` lists them):

| Tag | What was added |
| --- | --- |
| `milestone-1` | Project setup, `Matrix` class, unit tests |
| `milestone-2` | MNIST loader, `Layer`, `Network`, forward pass |
| `milestone-3` | Loss, backpropagation, gradient descent, training |
| `milestone-4` | Saving and loading trained models, command-line interface |

## References

1. Michael Nielsen, *Neural Networks and Deep Learning*. http://neuralnetworksanddeeplearning.com
2. Ian Goodfellow, Yoshua Bengio, and Aaron Courville, *Deep Learning*, MIT Press, 2016. https://www.deeplearningbook.org
3. Y. LeCun, L. Bottou, Y. Bengio, and P. Haffner, "Gradient-Based Learning Applied to Document Recognition," *Proceedings of the IEEE*, 1998. (Introduced MNIST.)
4. 3Blue1Brown, *Neural Networks* video series. https://www.youtube.com/@3blue1brown
5. C++ reference. https://en.cppreference.com
6. GoogleTest user guide. https://google.github.io/googletest
7. CMake documentation. https://cmake.org/documentation