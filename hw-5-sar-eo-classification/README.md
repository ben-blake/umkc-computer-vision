# HW5: Transfer Learning for SAR/EO Image Recognition

A convolutional network, subspace models and label splitting with a triplet loss for classifying paired SAR and EO chips of 10 vehicle classes, from the PBVS SAR/EO challenge data (track2.zip), under the Common Test Conditions: the last 50 chips of each class are the test set.

MATLAB R2025b, with the Deep Learning, Statistics and Machine Learning, Image Processing and Parallel Computing toolboxes. Every network configuration was also trained with five seeds on a Colab T4 with a PyTorch port of the training loop (`colab/`).

## Method

track2.zip has 456,716 SAR/EO pairs. The chips of each class are put in order of track ID and image ID, both as numbers, and the last 50 are the test set; the 50 before them are a validation set for choosing epochs and settings. 653 training chips that are nearly constant or identical to a chip of another class are left out of training. The SAR chips come in sizes from 48 to 60 pixels square and are resized to 56 by 56; EO is 32 by 32.

- Q1 trains the course TinyVGG on SAR and EO resized to 64 by 64 as two channels, with the recipe of `train_tinyvgg.m`, class-balanced epochs of 20,000 chips and 30 epochs, and compares it with SAR alone, EO alone, natural sampling, track-balanced sampling, starting SAR from the EO network, and training without the test vehicles' tracks.
- Q2 trains the Eigenface, Fisherface and Laplacianface functions of HW4 on a joint EO-SAR vector, each block standardized and scaled to unit length, and classifies by the nearest training chip.
- Q3 fits a PCA (kd = 16) to the joint vectors in all 8 flips and rotations, partitions each class with a kd-tree into L = 2, 4 or 8 appearance labels per view, trains the network on (class, leaf) labels with PK minibatches of 8 classes, 2 labels and 4 chips, and adds a batch-hard triplet loss on the fc2 embedding.

## Result

| Model | Test accuracy (error), 500 chips |
| --- | --- |
| Q1 TinyVGG, SAR+EO, seed 0 | **65.2%** (34.8%) |
| Q1 TinyVGG, SAR+EO, 3 seeds / 5 Colab seeds | 62.7 ± 2.5% / 63.3 ± 1.9% |
| Q1 TinyVGG, EO / SAR, 3 seeds | 63.4% / 48.1% |
| Q1 TinyVGG, SAR+EO, test vehicles' tracks left out of training | 31.8% (24.4% on the 9 classes other than class 8) |
| Q2 joint Eigenface, d0 = 256, 1-NN | 61.4% (38.6%) |
| Q2 joint Fisherface / Laplacianface | 51.8% / 56.8% |
| Q3 chosen on validation: L = 4 and triplet, weight 1, margin 0.5 | 61.8% (38.2%); 63.2 ± 2.7% over 5 Colab seeds |
| Q3 PK sampling alone, 5 Colab seeds | 62.9 ± 1.4% |

Five things came out of it:

- The baseline network gets 65.2% top-1, an error of 34.8%. EO alone does as well (64.1% against 63.3% over five seeds, p = 0.26), and SAR alone is about 15 points worse.
- Most of that is recognizing vehicles the network has already seen. 300 of the 500 test chips are later frames of a training vehicle and are 88% right; the other 200 are 32% right. Trained without the test vehicles' tracks, the network falls to 32.3 ± 1.8%, about where the best team of the 2026 PBVS challenge was on its own test set, 30%, though that is a different version of the data.
- Joint Eigenface (61.4%) beats Fisherface (51.8%), p = 4e-7, the reverse of HW4: with 1 to 5 vehicles in six of the classes, LDA fits the training vehicles.
- Class-balanced sampling is worth 6.9 points over natural sampling (p = 0.003). Drawing a vehicle before a chip and starting SAR from the EO network do not help, and averaging the seeds helps only SAR alone.
- Label splitting and the triplet loss do not change the test accuracy over five seeds at any L, weight or margin (all 61.9% to 64.0%), and shuffled leaves do as well as real ones. The one place the triplet loss helped is the fc2 embedding: with class positives, 1-NN among vehicles other than the test chip's own finds the right class 48.0 ± 4.6% of the time over five seeds, against 30.1% for PK alone and 32.3% for the Q1 network (paired t p = 0.004 and 0.001), although its top-1 accuracy is no better.

![Q1 confusion matrices](results/q1_confusion.png)

## Files

| File | What it does |
| --- | --- |
| **Functions** | |
| `getTinyVGG.m` | Q1, the course TinyVGG as a dlnetwork, He initialization |
| `hw5_train_cnn.m` | Q1 and Q3, the training loop of `train_tinyvgg.m`: Adam, cosine schedule, weight decay, clipping, D4 augmentation, class-balanced, track-balanced, natural and PK sampling, appearance targets, triplet loss |
| `hw5_predict_cnn.m` | class probabilities, target probabilities and fc2 embeddings of a trained network |
| `getTripletLoss.m` | Q3, batch-hard triplet loss on L2-normalized embeddings |
| `getKDTreeLabels.m`, `getKDTreeLeaf.m` | Q3, kd-tree partition by median splits on the dimension of largest variance, and the leaf of new points |
| `hw5_joint.m` | Q2 and Q3, the joint EO-SAR vector |
| `getEigenface.m`, `getFisherface.m`, `getLaplacianface.m` | Q2, the HW4 models, unchanged |
| `hw5_inputs.m`, `hw5_view.m` | 64 by 64 network inputs, and the 8 flips and rotations |
| `hw5_run.m`, `hw5_run_queue.m`, `hw5_specs.m`, `hw5_batch.m` | one network run, a queue of runs, the list of runs, and a script as a logged batch job |
| `hw5_mcnemar.m`, `hw5_plot_confusion.m`, `hw5_save_figure.m`, `hw5_config.m` | McNemar's exact test, confusion plots, figure export, shared settings |
| **Scripts** | |
| `hw5_q0_data.m` | reads track2.zip, splits it, flags bad training chips, writes `hw5_data.mat` and the test and validation manifests |
| `hw5_q1_cnn.m` | Q1 figures and numbers |
| `hw5_q2_subspace.m` | Q2 |
| `hw5_q3_labels.m` | Q3 PCA, kd-trees and appearance labels |
| `hw5_q3_triplet.m` | Q3 figures and numbers |
| **Checks** | |
| `hw5_verify.m` | checks the split, the network and training step against the course code, the kd-tree and triplet loss against brute force, the subspace models, and that the saved results reproduce |
| `colab/hw5_torch.py`, `colab/hw5_colab.py`, `colab/requirements.txt` | the PyTorch port, the five-seed runs on Colab, and the package versions they used |
| `colab/hw5_port_reference.m` | reference numbers the port must match |
| `colab/hw5_colab_log.txt`, `colab/hw5_colab_summary.py` | the five-seed Colab output, and the means, SDs and paired t-tests computed from it |
| `tinyvgg/` | the course TinyVGG code that the network and training recipe follow and that `hw5_verify` checks against |
| **Data and output** | |
| `track2.zip`, `hw5_data.mat`, `runs/*.mat` | the challenge data, the chips as arrays, and the trained networks; not checked in |
| `runs/*.log` | the log of every training run and script |
| `hw5_q1_results.mat`, `hw5_q2_results.mat`, `hw5_q3_labels.mat`, `hw5_q3_results.mat` | the saved numbers behind every figure and table |
| `sar-eo.jpg` | the example figure of the assignment |
| `results/` | every figure in the report, and the test and validation manifests |
| `hw5.sar-eo-classification.docx` | the submitted write-up |

## Running it

`cd` into this folder in MATLAB with `track2.zip` in it; the challenge download link is in the assignment and in `colab/hw5_colab.py`. `hw5_q0_data` calls the `unzip` and `shasum` command-line tools, which macOS and Linux have. The data are extracted to `~/Data/hw5-sar-eo-track2`, outside the repository, because MATLAB's file browser and Git integration stall on 913,000 files.

```matlab
>> hw5_q0_data                          % about 7 minutes in a batch job with 3 workers
>> hw5_run_queue(hw5_specs("q1"))       % 13 networks, 12-21 minutes each on a 4-core CPU
>> hw5_q2_subspace                      % about 12 minutes
>> hw5_q3_labels
>> hw5_run_queue(hw5_specs("q3"))       % 11 networks
>> hw5_q1_cnn
>> hw5_q3_triplet
```

The long steps were run as batch jobs, for example `batch(parcluster("Processes"), @hw5_run_queue, 1, {hw5_specs("q1")})`, so that they write their logs to `runs/`. Everything is seeded, so the MATLAB numbers reproduce. To check the results (it needs `hw5_data.mat` and the trained networks in `runs/`):

```matlab
>> hw5_verify
```

The five-seed runs need a GPU. On Colab, upload `colab/hw5_torch.py` and `colab/hw5_colab.py` to a GPU runtime, install `colab/requirements.txt` if the versions differ, and run `python hw5_colab.py`; it downloads `track2.zip` itself and prints a result line per run, about two and a half hours on a T4. `python hw5_colab_summary.py hw5_colab_log.txt` turns those lines into the means, standard deviations and paired t-tests of the report.

## AI Use Disclosure

Anthropic Claude Code was utilized on this assignment. Its contributions were: writing the MATLAB implementations, the PyTorch port and the verification script, running the experiments, generating the figures, and drafting the report text. I set the direction, chose what to test, and reviewed and ran everything before submitting.

## Documentation Referenced

- `dlnetwork` - https://www.mathworks.com/help/deeplearning/ref/dlnetwork.html
- `adamupdate` - https://www.mathworks.com/help/deeplearning/ref/adamupdate.html
- `dlfeval`, `dlgradient` - https://www.mathworks.com/help/deeplearning/ref/dlfeval.html
- `imresize` - https://www.mathworks.com/help/matlab/ref/imresize.html
- `batch` - https://www.mathworks.com/help/parallel-computing/batch.html
- `tsne` - https://www.mathworks.com/help/stats/tsne.html
- `binofit` - https://www.mathworks.com/help/stats/binofit.html
- `confusionmat` - https://www.mathworks.com/help/stats/confusionmat.html
- A. Hermans, L. Beyer and B. Leibe, In Defense of the Triplet Loss for Person Re-Identification, 2017
- A. K. Menon et al., Long-tail learning via logit adjustment, ICLR 2021
- L. T. Ramos et al., 5th Multi-modal Aerial View Imagery Challenge: Classification - PBVS 2026, CVPR Workshops 2026
