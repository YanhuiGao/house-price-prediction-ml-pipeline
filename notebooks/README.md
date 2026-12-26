# Five steps from sales to estimates

[Project overview](../README.md) · [Data dictionary (PDF)](../data/real-estate-data-dictionary.pdf)

**Choose one column and follow it from step 1 through step 5.** Each row pairs two ways to complete the same task. You only need to run one file per row.

- **Path A · Jupyter notebooks** — Run one cell at a time and inspect the tables, charts and explanations as you go. Start here if you want to see how each decision affects the analysis.
- **Path B · Python scripts** — Run the five programs from the command line. The modular functions let you reuse a pipeline, debug a specific step or automate the sequence.

Both paths read the same CSV, share Python helpers and use the same splits, model settings and evaluation rules. Keep the full project together, including the src folder, whichever path you choose.

| Step | Path A · Notebook | Path B · Python script | What to check |
|---|---|---|---|
| 1 | [Prepare sales](01_prepare_sales.ipynb) | [prepare_sales.py](../src/prepare_sales.py) | Why 1,863 sales remain |
| 2 | [Build pipelines](02_model_pipelines.ipynb) | [model_pipelines.py](../src/model_pipelines.py) | How 22 inputs become 34 columns |
| 3 | [Validate models](03_validate_models.ipynb) | [validate_models.py](../src/validate_models.py) | How the training and scoring rows change |
| 4 | [Select the model](04_select_model.ipynb) | [select_model.py](../src/select_model.py) | Which model wins and how Joblib saves it |
| 5 | [Evaluate errors](05_evaluate_holdout.ipynb) | [evaluate_holdout.py](../src/evaluate_holdout.py) | Where the estimates miss and why |

## Set up once

From the project root, activate a Python 3.12 virtual environment and install the analysis dependencies.

```bash
python -m pip install -r requirements-dev.txt
```

## Path A · Run the notebooks

```bash
python -m jupyterlab
```

Open the notebooks folder. Start with 01 and run each notebook from top to bottom in a fresh kernel. Continue in numerical order through 05. Your results are in `outputs/notebook/`. You can stop here.

## Path B · Run the scripts

From the project root, run the commands in order. Each step uses files or functions from earlier steps.

```bash
python src/prepare_sales.py
python src/model_pipelines.py
python src/validate_models.py
python src/select_model.py
python src/evaluate_holdout.py
```

Your results are in `outputs/python/`. Running either path again replaces its own generated files. The [Streamlit application](../docs/streamlit_walkthrough.md) continues to use its packaged model.

[Training guide](../docs/model_training.md) · [Evaluation guide](../docs/evaluation_guide.md)
