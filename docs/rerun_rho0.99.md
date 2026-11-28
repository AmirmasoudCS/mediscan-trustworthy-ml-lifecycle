# Re-running the project with rho = 0.99

Run everything from the project root. Replace `NAME` with the validator's name.

## 0. Save the rho = 0.9 results

```
git add artifacts docs reports
git commit -m "Results with rho=0.9 (baseline already robust)"
git tag results-rho0.9
```

If Git says there is nothing to commit, continue.

## 1. Clean up

```
python scripts/reset_prepared.py
```

Then delete `artifacts/factflow.json` so the new facts do not mix with the old run
(Windows: `del artifacts\factflow.json`, macOS/Linux: `rm artifacts/factflow.json`).

If DVC complains about `data/prepared` later, run `dvc remove data/prepared.dvc` once
and continue.

## 2. Rebuild the base data and the EDA

```
python scripts/01_build_datasets.py
python scripts/02_eda.py
dvc add data/processed
git add data/processed.dvc artifacts docs reports
git commit -m "Rebuild Colored MNIST with rho=0.99"
git tag data-rho099-base
```

## 3. Build the prepared data, one version per commit

```
python scripts/03_prepare_data.py --version v1.0
dvc add data/prepared
git add data/prepared.dvc artifacts docs reports
git commit -m "Prepared data v1.0 (rho=0.99)"
git tag data-rho099-v1.0

python scripts/03_prepare_data.py --version v1.1
dvc add data/prepared
git add data/prepared.dvc artifacts docs reports
git commit -m "Add 10% unbiased data (v1.1, rho=0.99)"
git tag data-rho099-v1.1

python scripts/03_prepare_data.py --version v1.2
dvc add data/prepared
git add data/prepared.dvc artifacts docs reports
git commit -m "Add bias-aware sample weights (v1.2, rho=0.99)"
git tag data-rho099-v1.2
```

## 4. Train, evaluate, validate

```
python scripts/04_train.py
python scripts/05_evaluate_models.py
python scripts/06_validate_models.py --validator "NAME"
```

Optional ablations (then run stage 05 again):

```
python scripts/04_train.py --preset ablations
python scripts/05_evaluate_models.py
```

## 5. Save the results

```
git add artifacts docs reports
git commit -m "Models and validation at rho=0.99"
git tag results-rho099
```