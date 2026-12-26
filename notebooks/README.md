# Five steps from sales to estimates

Install requirements-dev.txt in a Python 3.12 environment. Start JupyterLab from the root and run each notebook in order, top to bottom. The two paths write to separate folders under outputs. Both start with the same raw CSV and share the Python helper modules. A full run replaces generated files in its own folder. The packaged app model stays unchanged.

| Step | Notebook | Python | Look for |
|---|---|---|---|
| 1 | [Prepare](01_prepare_sales.ipynb) | [Clean and split](../src/prepare_sales.py) | Missing materials and invalid dates |
| 2 | [Encode](02_model_pipelines.ipynb) | [Build pipelines](../src/model_pipelines.py) | 22 inputs become 34 columns |
| 3 | [Validate](03_validate_models.ipynb) | [Evaluate folds](../src/validate_models.py) | Random and forward error |
| 4 | [Select](04_select_model.ipynb) | [Choose and save](../src/select_model.py) | Validation and Joblib reload |
| 5 | [Evaluate](05_evaluate_holdout.ipynb) | [Analyze errors](../src/evaluate_holdout.py) | Residuals and learning curves |

```bash
python -m pip install -r requirements-dev.txt
python src/prepare_sales.py
python src/model_pipelines.py
python src/validate_models.py
python src/select_model.py
python src/evaluate_holdout.py
```

Review [training](../docs/model_training.md) and [evaluation](../docs/evaluation_guide.md) alongside the code.
