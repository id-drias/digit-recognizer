# Digit Recognizer: a CNN ensemble

Kaggle's classic computer-vision competition: recognise handwritten digits (0 to 9) in 28×28 grayscale images.

**Public leaderboard: 0.99660 accuracy**, with an ensemble of 10 small CNNs trained only on the competition's 42,000 images.

## Results

| Model | Measured on | Accuracy |
|---|---|---|
| PCA + k-nearest neighbours (baseline) | 5-fold cross-validation | 0.9755 (1,027 mistakes) |
| CNN, one model per fold | 5-fold cross-validation | 0.9957 (179 mistakes) |
| **Average of 10 CNNs** | **public leaderboard** | **0.99660** |

- The five folds score between 0.9943 and 0.9965, so the estimate is stable.
- Hardest digit: 9 (0.9921 accuracy). Easiest: 0 (0.9976).
- Most frequent confusions: 4 read as 9 (17 times), 9 read as 4 (12), 2 read as 7 (9), 1 read as 7 (8).

![The CNN's most confident mistakes](mistakes.png)

Several of the CNN's most confident "mistakes" clearly show the digit it predicted: a "3" that is a 5, a "4" that is a 7, two "9"s that are 4s. In those cases the label is wrong, not the model. Most of the others are handwriting a person would hesitate on too.

## What I learned

- **Convolutions win by a wide margin.** On the same images and folds, the CNN makes 179 mistakes where PCA + k-nearest neighbours makes 1,027: almost 6 times fewer.
- **Augmentation can run on the GPU.** Rotations, zooms and shifts are computed batch by batch with `affine_grid` and `grid_sample`, so there is no slow image pipeline, and the network sees a new version of every digit at each epoch.
- **No early stopping needed.** With a one-cycle learning rate, validation accuracy climbs steadily and is at its best in the last epochs, so the final weights are kept and the validation folds never influence training.
- **Ensembling smooths the last details.** Adding 5 models trained on all the images changed 21 of the 28,000 test predictions.
- **At this level, the remaining errors are mostly in the data:** mislabelled images and ambiguous handwriting.
- **Honest data only.** Kaggle's images come from the original MNIST dataset, so training on MNIST would give a meaningless 1.000. This solution only uses the competition's training images.

## Approach

1. **Data:** 42,000 labelled images and 28,000 test images, pixels scaled to 0–1. The classes are balanced (3,795 to 4,684 images per digit).
2. **Baseline:** PCA to 40 components, then k-nearest neighbours (k = 4, weighted by distance).
3. **CNN** (326,410 weights): 3×3, 3×3 and 5×5 stride-2 convolutions with 32 channels, the same with 64 channels, then a 4×4 convolution to 128 features and a linear layer. ReLU and batch normalisation after every convolution, 40% dropout.
4. **Augmentation:** random rotation (±10°), zoom (±10%) and shift (up to 10% of the width), applied on the GPU. No flips: a flipped 2 is not a digit.
5. **Training:** Adam with a one-cycle learning rate (up to 0.003), 30 epochs, batches of 128.
6. **Validation:** stratified 5-fold cross-validation; the out-of-fold predictions feed the error analysis.
7. **Submission:** the average probabilities of 10 CNNs: the 5 fold models and 5 trained on all images with different seeds. Training time: 14 minutes on a Kaggle T4 GPU.

![Training loss and validation accuracy per fold](learning-curves.png)

## Next steps

- Pseudo-labelling: add the test images the ensemble is surest about to the training data
- Elastic distortions, the classic augmentation for handwriting
- More models in the ensemble, or test-time augmentation

## Repository

- `digit-recognizer.ipynb`: the full notebook with its outputs, committed from Kaggle

## Data

Kaggle's Digit Recognizer competition, built from MNIST (Yann LeCun, Corinna Cortes and Christopher J. C. Burges).

## Tools

Python · NumPy · pandas · scikit-learn · PyTorch · Matplotlib · Kaggle Notebooks (T4 GPU)
