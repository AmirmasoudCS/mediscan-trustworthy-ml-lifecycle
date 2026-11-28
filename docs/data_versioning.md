# Data Versioning with DVC

Data files are large and are regenerated deterministically from seeded scripts, so
Git stores only small `.dvc` pointer files and DVC stores the data itself. Each
data version is one Git commit plus a tag.

| Version | Content |
|---------|---------|
| v1.0 | Original Colored MNIST (rho = 0.99), integrity-checked and normalized |
| v1.1 | v1.0 + 5,000 unbiased recolored/rotated copies of training images (10%) |
| v1.2 | v1.1 + bias-aware sample weights |

The generated table with dates and measured rho is in `docs/data_versions.md`.

## One-time setup

```
pip install dvc
dvc init
git add .dvc .dvcignore
git commit -m "Initialize DVC"

dvc add data/processed
git add data/processed.dvc data/.gitignore
git commit -m "Track base Colored MNIST data (stage 01 output)"
```

## Creating each version (run in order)

```
python scripts/03_prepare_data.py --version v1.0
dvc add data/prepared
git add data/prepared.dvc data/.gitignore artifacts docs reports
git commit -m "Add Colored MNIST training data v1.0"
git tag data-v1.0

python scripts/03_prepare_data.py --version v1.1
dvc add data/prepared
git add data/prepared.dvc artifacts docs reports
git commit -m "Add 10% unbiased data (v1.1)"
git tag data-v1.1

python scripts/03_prepare_data.py --version v1.2
dvc add data/prepared
git add data/prepared.dvc artifacts docs reports
git commit -m "Add bias-aware sample weights (v1.2)"
git tag data-v1.2
```

## Going back to an older version

```
git checkout data-v1.0
dvc checkout
```

## Notes

- A DVC remote is optional here: anyone can regenerate every version by running
  stages 01 and 03, because all randomness is seeded. For a shared team setup, add
  one with `dvc remote add -d storage <path-or-url>` and `dvc push`.
- Prepared files store images as float16 to save disk space; `load_prepared()`
  converts them back to float32.