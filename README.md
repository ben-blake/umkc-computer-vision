# umkc-computer-vision

Coursework for ECE/CS 5582 - Computer Vision at UMKC, Fall 2026.

| Assignment | Topic | Result |
| --- | --- | --- |
| [hw1-image-formation](hw1-image-formation/) | HSV color histograms for scene recognition, homography from SIFT matches by SVD | 60.5% on 15 NWPU classes against 6.7% chance; homography agrees with 84% of the matches |
| [hw2-log-keypoints](hw2-log-keypoints/) | Key points from scale space extrema of a LoG pyramid, compared with SIFT | 60% to 73% of non-edge LoG key points have a SIFT key point within 3 px against 7% to 14% by chance |
| [hw3-gradient-features](hw3-gradient-features/) | SIFT, dense SIFT and HoG aggregated by Fisher vector and VLAD over a PCA-reduced GMM | 57.2% for dense SIFT Fisher vectors on 15 NWPU classes against 6.7% chance; Fisher vectors beat VLAD in all 18 models |
| [hw4-subspace-methods](hw4-subspace-methods/) | Eigenface, Fisherface and Laplacianface models for face recognition, retrieval and KNN-driven local models | Fisherface 56.3% on 810 faces of 111 unseen subjects against under 1% chance; local Fisherface models 92% |
| [hw-5-sar-eo-classification](hw-5-sar-eo-classification/) | TinyVGG on paired SAR/EO vehicle chips, Fisherface and Laplacianface baselines, kd-tree label splitting with a batch-hard triplet loss | 65.2% top-1 (34.8% error) on the 500 test chips; 88% on test chips of vehicles seen in training against 32% on new ones |

Everything runs in MATLAB R2025b and needs the Image Processing, Computer Vision, and Statistics and Machine Learning toolboxes; HW5 also needs the Deep Learning and Parallel Computing toolboxes. Each folder has its own README with the method, results and how to run it.
