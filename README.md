# Music Genre Classification with CNNs

Automatic classification of music into 10 genres from Mel-spectrograms, comparing a CNN trained from scratch with a ResNet-18 model that routes each sample to one of four specialised classifiers (LGNet) [1].



![Mel-spectrograms of one track per genre](results/spectrograms_by_genre.png)

## Results

Both models were evaluated on 1,960 test spectrograms from 140 songs that were not used for training or validation.

| Model | Framework | Accuracy | Macro F1 |
|---|---|---|---|
| Baseline CNN | TensorFlow / Keras | 79.13% | 0.79 |
| **LGNet (ResNet-18)** | PyTorch | **80.05%** | **0.80** |

The gap between the models is small. LGNet was better on classical (F1 0.96 vs 0.90) and blues (0.90 vs 0.85), while the baseline was better on rock (0.59 vs 0.55).

**Fine-tuning made the largest difference for LGNet:**

| ResNet-18 backbone | Accuracy |
|---|---|
| Fully frozen | 56.28% |
| Only the last block (`layer4`) fine-tuned | 70.10% |
| Fully fine-tuned | **80.05%** |

**Baseline CNN experiments:**

| Variant | Accuracy |
|---|---|
| Final model (AdamW, augmentation, moderate dropout) | **79.13%** |
| Adam instead of AdamW | 78.37% |
| Without augmentation | 77.50% |
| Dropout in every convolutional block | 75.61% |

## Dataset

The project uses the [GTZAN dataset](https://www.kaggle.com/datasets/andradaolteanu/gtzan-dataset-music-genre-classification) [3]: 1,000 tracks of 30 seconds, 100 per genre. Its known faults, documented by Sturm [2], were corrected before training:

- **51 tracks removed:** 45 exact duplicates, 2 damaged files and 4 tracks that did not fit any of the 10 genres
- **32 tracks relabelled** after checking Last.fm tags and listening to the disputed tracks (see [`data/relabelled_tracks.csv`](data/relabelled_tracks.csv))
- **949 tracks kept**

### Preprocessing

1. Each track was cut into 3-second segments with a 2-second step, giving 14 segments per track.
2. Each segment was converted to a Mel-spectrogram with 128 Mel bands on a decibel scale, using Librosa.
3. Spectrograms were saved as 128 × 128 images without axes or margins.

### Splitting by song

Segments of the same song are very similar, so splitting them at random would let a model recognise songs instead of genres. The data was therefore split **by song**, stratified by genre. Different versions or excerpts of the same song were also kept out of the training and test sets at the same time.

| Set | Songs | Spectrograms |
|---|---|---|
| Training (70%) | 666 | 9,324 |
| Validation (15%) | 143 | 2,002 |
| Test (15%) | 140 | 1,960 |

## Models

**Baseline CNN.** Four convolutional blocks (16, 32, 64 and 128 filters) with batch normalisation and max pooling, followed by global average pooling, a dense layer of 128 neurons and a softmax output. It has about 115,000 trainable parameters.

**LGNet.** Based on the architecture proposed by Liu et al. [1]:

- an ImageNet-pretrained **ResNet-18** extracts a 512-dimensional feature vector
- a **gated routing network** scores four expert classifiers
- **four MLP experts** learn together during training, and only the highest-scoring one makes the prediction at test time

The router is frozen after epoch 10, so the experts can specialise. Both models use AdamW, learning rate reduction, early stopping and light augmentation of the training data (random time shift and contrast).

## Error analysis: rock

Rock was the weakest class for both models. The analysis combined confusion matrices with manual inspection of selected spectrograms.

![Confusion matrices of both models](results/confusion_matrices.png)

| Of 210 rock samples | Baseline CNN | LGNet |
|---|---|---|
| Correctly classified | 112 | 102 |
| Mistaken for metal | 34 | 36 |
| Mistaken for country | 26 | 40 |
| Precision / recall | 0.66 / 0.53 | 0.65 / 0.49 |

A likely reason is the diversity of rock. Hard rock has dense distortion, much like metal, while acoustic and folk rock has clean harmonics and little percussion, closer to country. LGNet may struggle more because a single expert decides at test time, although a mixed genre could benefit from combining several.

## Limitations

- **Small dataset:** 949 songs and 10 genres are not enough to represent real-world music.
- **Overfitting:** both models reached 99–100% training accuracy, against 79–80% on the test set.
- **Repeated artists:** the same artist can appear in both training and test sets, which may make the results somewhat optimistic.


Possible next steps are larger datasets such as FMA or MTG-Jamendo, letting two experts decide together, and Audio Spectrogram Transformers.

## Notebooks

| Notebook | Content |
|---|---|
| [`01_baseline_cnn.ipynb`](notebooks/01_baseline_cnn.ipynb) | Training and evaluation of the baseline CNN |
| [`02_lgnet.ipynb`](notebooks/02_lgnet.ipynb) | Training and evaluation of LGNet |

Both contain the final models with saved training logs, plots and test results, so they can be read without running them. Comments and output are in Serbian. The other variants from the tables above are not included.

### Running them

The notebooks were written for Google Colab with an NVIDIA T4 GPU. Audio files, spectrograms and the preprocessing code are not included, so the data has to be prepared first:

1. Download [GTZAN from Kaggle](https://www.kaggle.com/datasets/andradaolteanu/gtzan-dataset-music-genre-classification) and create the spectrograms as described in [Preprocessing](#preprocessing).
2. Arrange them in this layout and compress them into a ZIP file:
   ```
   train/<genre>/*.png
   val/<genre>/*.png
   test/<genre>/*.png
   ```
3. Upload the ZIP to Google Drive and set `zip_path` in the notebook.

Outside Colab, remove the Google Drive lines, adjust the paths and install:

```bash
pip install tensorflow torch torchvision scikit-learn matplotlib seaborn
```

## References

1. Liu, Z., Bian, T., & Yang, M. (2023). *Locally activated gated neural network for automatic music genre classification.* Applied Sciences, 13(8), 5010. https://doi.org/10.3390/app13085010
2. Sturm, B. L. (2013). *The GTZAN dataset: Its contents, its faults, their effects on evaluation, and its future use.* [arXiv:1306.1461](https://arxiv.org/abs/1306.1461).
3. Tzanetakis, G., & Cook, P. (2002). *Musical genre classification of audio signals.* IEEE Transactions on Speech and Audio Processing, 10(5), 293–302.
4. He, K., Zhang, X., Ren, S., & Sun, J. (2016). *Deep residual learning for image recognition.* CVPR, 770–778.
