# Dataset

The project uses the **Blog Authorship Corpus**, a large collection of blog posts labeled by author.

The raw corpus and generated pickle files are not included in this repository. Run
`notebooks/blog_authorship_preprocessing.ipynb` to clean the text, create character-level token sequences, split authors across train/validation/test partitions, and generate:

```text
data/final_authorship_data.pkl
```

The training and evaluation code expects the pickle file to contain:

- `X_train`, `X_val`, and `X_test`
- `author_indices_train`, `author_indices_val`, and `author_indices_test`

Keep author identities separated across evaluation splits whenever possible to avoid identity leakage.
