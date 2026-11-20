# Real Estate Analytics & House Price Prediction

An end-to-end analytics and machine learning workflow for understanding residential property prices and estimating transaction values. The solution combines exploratory data analysis, feature engineering, comparative regression modeling, and an interactive Streamlit application, with a modular Python pipeline and Docker deployment.

**Tech stack:** Python · pandas · NumPy · scikit-learn · Plotly · Streamlit · Jupyter Notebook · Docker

## Overview

Property prices reflect a combination of building characteristics, transaction history, local amenities, and neighborhood demographics. This project analyzes these relationships and evaluates four regression approaches to estimate residential sale prices in USD. The resulting dashboard supports interactive data exploration, individual price estimates, and model diagnostics.

**Core capabilities**
- **Data analysis:** Dataset profiling, descriptive statistics, interactive filtering, price distributions, and feature-level comparisons.
- **Data preparation:** Duplicate handling, missing-value treatment, category normalization, outlier filtering, and engineered predictors.
- **Model comparison:** Linear Regression, Decision Tree, Random Forest, and Neural Network (MLP).
- **Model evaluation:** Train/validation/test split, MAE, MSE, RMSE, R², and residual diagnostics.
- **Application delivery:** Reusable object-oriented Python modules, a four-page Streamlit dashboard, and Docker-based execution.

## Analytics & Modeling Workflow

### Data preparation and feature engineering

The `DataProcessor` pipeline cleans the source real-estate records, standardizes selected categorical values, filters extreme lot sizes, and creates model-ready features. Derived predictors include **property age**, a **property-characteristics indicator**, and a **transaction-period indicator**. Categorical property attributes are one-hot encoded.

Predictors cover property characteristics (such as floor area, bedrooms, bathrooms, and lot size), transaction attributes, nearby amenities, and neighborhood demographics. The prediction target is **`price`** (USD).

### Model development and evaluation

Data is divided into **70% training, 15% validation, and 15% testing** using a fixed random seed (`1234`). Four regression models are trained and compared:

| Model | Purpose |
| --- | --- |
| Linear Regression | Interpretable baseline |
| Decision Tree Regressor | Captures nonlinear decision rules |
| Random Forest Regressor | Ensemble model selected for application predictions |
| Neural Network (MLP Regressor) | Nonlinear neural-network benchmark |

The MLP uses standardized inputs. Models are compared using **MAE, MSE, RMSE, and R²** on training and validation data. The selected **Random Forest** model and its feature schema are saved for inference; the application also provides held-out test-set diagnostics.

**Recorded validation MAE (Random Forest): approximately $71,379.** This is above the project's $70,000 MAE objective. It is a validation result, not a claim about test-set performance. Current results can be reproduced by running the training pipeline with the same input data.

## Interactive Dashboard

The Streamlit application provides four complementary views:

| Page | What it shows |
| --- | --- |
| **Data Overview** | Dataset size, price summaries, sample records, descriptive statistics, and missing-value checks |
| **Data Exploration** | Interactive property-type and price filters, price distributions, category comparisons, and feature-versus-price plots |
| **Price Prediction** | User-defined property and neighborhood inputs with a Random Forest price estimate |
| **Model Performance** | Test-set MAE, RMSE, R², actual-versus-predicted values, and residual analysis |

### Data Exploration

![Interactive data exploration dashboard](assets/screenshots/data-exploration.png)

### Price Prediction

![House price prediction dashboard](assets/screenshots/price-prediction.png)

### Model Performance

![Model performance dashboard](assets/screenshots/model-performance.png)

> Screenshot paths assume the PNG files use the names above in `assets/screenshots/`. Update the links if your saved filenames differ.

## Repository Structure

```text
house-price-prediction-ml-pipeline/
├── app/
│   └── dashboard.py
├── pages/
│   ├── 1_Data_Overview.py
│   ├── 2_Data_Exploration.py
│   ├── 3_Price_Prediction.py
│   └── 4_Model_Performance.py
├── src/
│   ├── data_processor.py
│   ├── model_trainer.py
│   └── predictor.py
├── notebooks/
│   ├── 1. data_processor.ipynb
│   ├── 2. model_trainer.ipynb
│   └── 3. predictor.ipynb
├── data/
│   ├── raw/
│   └── processed/
├── models/
├── assets/screenshots/
├── Dockerfile
├── requirements.txt
└── README.md
```

The [data processing](notebooks/1.%20data_processor.ipynb), [model training](notebooks/2.%20model_trainer.ipynb), and [prediction](notebooks/3.%20predictor.ipynb) notebooks document the analytical workflow. The corresponding `src/` modules provide a repeatable, object-oriented implementation.

## Run Locally

From the repository root, create a Python environment and install dependencies:

```bash
python -m venv .venv
python -m pip install -r requirements.txt
```

Activate the environment before installing packages or running the commands (`.venv\Scripts\Activate.ps1` on Windows PowerShell; `source .venv/bin/activate` on macOS/Linux).

Run the processing, training, and prediction stages in order:

```bash
python src/data_processor.py
python src/model_trainer.py
python src/predictor.py
```

The pipeline expects `data/raw/real_estate.csv` and produces the cleaned dataset, serialized Random Forest model, feature-column schema, and saved validation/test splits.

Launch the dashboard:

```bash
streamlit run app/dashboard.py
```

Open **http://localhost:8501**.

## Docker Deployment

Build and run the application from the repository root:

```bash
docker build -t house-price-prediction .
docker run --rm -p 8501:8501 house-price-prediction
```

Open **http://localhost:8501**. The Docker build requires the application dependencies and runtime data/model artifacts to be available. The image itself is not committed to the repository.

## Considerations & Next Steps

The dataset's coverage and size constrain generalization to other locations and market conditions. Potential improvements include further feature engineering, hyperparameter optimization, model explainability, and prediction intervals. Model quality should be assessed on untouched test data before use in decision-making.

*Predictions are illustrative estimates, not property appraisals.*
