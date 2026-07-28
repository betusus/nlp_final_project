# Style Fingerprint: Authorship Verification with Metric Learning

Style Fingerprint is an educational natural language processing project that determines whether two texts were likely written by the same author. Instead of treating each writer as a fixed classification class, the project learns a reusable writing-style embedding with a Siamese neural network and triplet loss.

> The system estimates stylistic similarity. It should not be used as definitive forensic evidence or as the sole basis for identity-related decisions.

## Project Overview

The pipeline models author-specific patterns such as character usage, punctuation habits, word choice, and local character sequences. Texts from the same author are encouraged to lie close together in the embedding space, while texts from different authors are pushed farther apart.

The original course project was prepared by **Betül Savaş** and **Cerensu Karameşe**.

## Method

1. Clean raw blog text and remove markup or technical noise.
2. Filter text and author frequencies to reduce extreme imbalance.
3. Convert texts into fixed-length character-level token sequences.
4. Generate anchor-positive-negative triplets:
   - anchor and positive: texts by the same author
   - negative: text by a different author
5. Encode each text with a multi-kernel one-dimensional CNN.
6. Optimize the embedding space using triplet loss.
7. Compare embeddings using Euclidean distance and cosine similarity.
8. Select a verification threshold on validation data and evaluate once on a separate test split.

## Model Architecture

The main `StyleEncoder` contains:

- Character embedding layer
- Parallel 1D convolution branches with kernel sizes 3, 5, and 7
- ReLU activations and global max pooling
- Feature concatenation and dropout
- Fully connected projection to a 128-dimensional embedding
- L2 normalization

The Siamese wrapper applies the same encoder to the anchor, positive, and negative texts. The triplet objective reduces anchor-positive distance while enforcing a margin from anchor-negative pairs.

An experimental CNN-BiLSTM encoder is included separately and is clearly marked as unvalidated.

## Repository Structure

```text
.
├── src/
│   ├── models/
│   │   ├── encoder.py
│   │   ├── siamese.py
│   │   └── lstm_encoder_experimental.py
│   ├── losses/
│   │   └── triplet_loss.py
│   ├── training/
│   │   └── train.py
│   └── inference/
│       ├── verifier.py
│       └── evaluate.py
├── notebooks/
│   ├── blog_authorship_preprocessing.ipynb
│   └── triplet_generator_experiments.ipynb
├── docs/
│   └── project_presentation_tr.pdf
├── checkpoints/
│   └── README.md
├── DATASET.md
├── requirements.txt
├── LICENSE
└── README.md
```

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Prepare the data by following [DATASET.md](DATASET.md). The expected output is:

```text
data/final_authorship_data.pkl
```

## Training

Run training from the repository root:

```bash
python -m src.training.train \
  --data data/final_authorship_data.pkl \
  --epochs 150 \
  --steps-per-epoch 100 \
  --batch-size 16 \
  --save-every 10
```

Checkpoints are saved only at the requested interval instead of after every optimization step.

## Evaluation

First determine a threshold on validation data:

```bash
python -m src.inference.evaluate \
  --data data/final_authorship_data.pkl \
  --checkpoint checkpoints/encoder_epoch_150.pth \
  --split val
```

Then report final performance on a separate test split:

```bash
python -m src.inference.evaluate \
  --data data/final_authorship_data.pkl \
  --checkpoint checkpoints/encoder_epoch_150.pth \
  --split test
```

For a strict evaluation, the threshold selected on validation data should be fixed before test evaluation. The provided script prints this methodological reminder because tuning and reporting on the same pairs would produce optimistic results.

## Direct Text Comparison

`AuthorVerifier` supports:

- Pairwise text-vector comparison
- Euclidean distance
- Cosine similarity
- Author profile creation from multiple texts
- Claimed-author verification against a stored style profile

The verifier expects tokenized text vectors produced with the same preprocessing and vocabulary used during training.

## Data and Checkpoint Policy

The repository intentionally excludes:

- Raw corpus files
- Generated pickle or NumPy arrays
- Trained model checkpoints
- Notebook cache files

This keeps the repository small and avoids redistributing dataset content. Selected model weights can be published separately through GitHub Releases.

## Limitations

- Writing style changes with topic, time, language, and text length.
- Character-level similarity can capture content or formatting cues in addition to author style.
- Thresholds may not transfer reliably across datasets or domains.
- Author overlap between train and evaluation splits can inflate performance.
- The current project does not provide a production API or raw-text tokenizer for deployment.
- The experimental CNN-BiLSTM encoder has not been validated.

## Future Work

- Add hard-negative mining
- Separate threshold calibration from final testing programmatically
- Add ROC-AUC, equal error rate, and distance-distribution plots
- Package preprocessing into reusable Python modules
- Add a raw-text inference pipeline and REST API
- Compare character CNN embeddings with transformer-based encoders

## Authors

- Betül Savaş
- Cerensu Karameşe
