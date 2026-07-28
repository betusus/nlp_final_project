# Model Checkpoints

Trained `.pth` files are intentionally excluded from Git because they are generated artifacts.

Train a new model with:

```bash
python -m src.training.train --data data/final_authorship_data.pkl
```

For public releases, attach selected checkpoints to a GitHub Release and document the model configuration and dataset split used to produce them.
