TinyVGG32 -- GNU Octave classification on NWPU-RESISC45

Code: /home/lizhu/my.research/TinyVGG/matlab
Models/results: /home/lizhu/my.research/TinyVGG/data
Source images: /home/lizhu/my.dataset/NWPU-RESISC45

The loader reads the original 256x256 JPGs and resizes directly to 32x32
using bicubic interpolation with antialiasing (8x downscaling). Resized
images are held in RAM (~97 MB uint8), never written as a separate dataset.
The older resisc45_rgb64_v1.mat cache is unused. Source files are unchanged.
Five source grayscale images are replicated into three RGB channels.

Architecture (convolutions have padding 1):
Input                         32x32x3
Conv 3x3, stride 2, 16 + ReLU  16x16x16
Conv 3x3, stride 2, 32 + ReLU   8x8x32
Conv 3x3, stride 2, 64 + ReLU   4x4x64
Flatten                       1024
Fully connected + ReLU        256
Fully connected + ReLU        128
Fully connected + softmax      45

324,685 learned parameters including biases.
1,001,088 MACs/image; 0.977625 kMACs per 32x32 input pixel.
These counts exclude image loading/resizing, normalization, bias additions,
ReLU and softmax. Raw FP32 weights: 1,298,740 bytes.
Raw FP16 weights: 649,370 bytes (634.15 KiB). MAT-file sizes differ.

Fixed numeric filename split, independently in each of 45 classes:
001-500 training (22,500 images), 501-600 validation (4,500),
601-700 testing (4,500). Only training examples are shuffled/augmented.
The split manifest records every selected file. Best checkpoint selection
uses validation accuracy, with validation cross-entropy as tie breaker.
Test images are evaluated after training and never select a checkpoint.
This exact split and downscaled architecture are custom experimental settings.

Training: FP32 activations, weights, gradients, Adam moments and updates.
Objective: average softmax cross-entropy + (1e-4/2)*sum(weight.^2).
Biases are not regularized. Adam beta1=.9, beta2=.999, epsilon=1e-8.
Global gradient norm clip 5. Batch size 64, 20 epochs, seed 7.
Cosine learning-rate decay 1e-3 to 1e-4 across 20 epochs.
He initialization, train-only per-channel mean/std, random horizontal
reflection and multiples-of-90-degree rotation of training images.
Training curves show augmented minibatch means and full validation metrics.

Prerequisites: GNU Octave, image package, and a graphics toolkit (gnuplot).
Run from a shell:
  cd /home/lizhu/my.research/TinyVGG/matlab
  OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 octave --no-gui --quiet --eval "demo_tinyvgg('full');"
Tests:
  octave --no-gui --quiet --eval "test_tinyvgg();"
Small pipeline check (4 training/2 validation/2 test images per class):
  octave --no-gui --quiet --eval "demo_tinyvgg('smoke');"

Main outputs:
  data/tinyvgg32_latest.mat -- optimizer/RNG/history for exact resume
  data/tinyvgg32_best_fp32.mat -- validation-selected model
  data/tinyvgg32_best_fp16.mat -- same weights stored as binary16 bit patterns
  data/tinyvgg32_results/ -- metrics, predictions, confusion, split, figures
Resume, adding 10 epochs (original 20-epoch LR schedule remains fixed):
  train_tinyvgg(struct('resume','/home/lizhu/my.research/TinyVGG/data/tinyvgg32_latest.mat','epochs',10));
Old 64x64 checkpoints cannot resume the new architecture.

Prediction (source image path or uint8 image; resized directly to 32x32):
  predict_tinyvgg('/home/lizhu/my.research/TinyVGG/data/tinyvgg32_best_fp16.mat', '/path/to/image.jpg');

FP16 export uses genuine IEEE binary16 values stored as uint16 bits,
round-to-nearest ties-to-even. Octave inference decodes these into FP32
for arithmetic. The comparison measures FP16 WEIGHT STORAGE effects;
it does not claim native FP16 execution or FP16 throughput improvements.
Tests cover analytic layer/input gradients, softmax numerical stability,
exhaustive finite binary16 round trips, and optimizer fitting a tiny batch.

Dataset reference: Cheng, Han, Lu. Remote Sensing Image Scene Classification:
Benchmark and State of the Art. Proceedings of the IEEE 105(10), 2017.
https://doi.org/10.1109/JPROC.2017.2675998
