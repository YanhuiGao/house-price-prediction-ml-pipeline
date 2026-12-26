![House price prediction](assets/project-banner.png)

# House Price Prediction

[Start with the notebooks](notebooks/README.md) · [Model comparison](#model-comparison) · [Explore the four screens](docs/streamlit_walkthrough.md) · [Run locally or in Docker](docs/deployment_guide.md)

How closely can a buyer estimate a sale price from information available at listing time? This project follows 1,883 historical sales from raw data to an interactive estimate in US dollars. It assumes buyers know the monthly property tax and can obtain a comparable insurance quote before making an offer.

**Random Forest** had the lowest mean absolute error in all three forward windows. Its average absolute error on 280 test sales was **$76,732**. The model tended to overprice inexpensive homes and underprice expensive ones, a pattern worth checking before trusting an individual estimate.

## Key features

- Follow the same five steps in [Jupyter or Python](notebooks/README.md), from data checks to error analysis.
- Compare four regressors with two simple benchmarks on identical splits. Inspect the neural network’s training curve and see where it starts to overfit.
- Change one of 22 fields in Streamlit and trace the estimate through the fitted trees. The app loads a complete scikit-learn pipeline saved with Joblib.

## Machine learning workflow

![Read, clean, split, select inputs, fit, validate, compare and select the forest](assets/charts/selection-workflow.png)

One unusually large lot and 19 impossible construction dates leave 1,863 usable sales. A fixed random split assigns 1,304 to development, 279 to validation and 280 to testing. Only the development records guide model selection.

The model receives 19 numeric fields and three categorical fields. One-hot encoding turns the three categories into 15 indicators, yielding **34 model columns**. Sale year sets the time windows and helps check dates. It stays outside the fitted predictors. [See how the inputs are prepared](docs/feature_engineering.md).

### Five-fold cross-validation

We shuffle the development sales into five groups. Each group takes one turn as the evaluation sample while the remaining four train the model, and we average the five errors.

**Why use five folds?** Every home gets a turn as an unseen example, reducing the influence of a single lucky split.

### Forward time windows

We train on earlier years and predict sales in 2007–09, 2010–12 and 2013–16 in turn. The training history grows at each step, and each of the 719 later sales contributes equally to the combined error.

**Why use time windows?** They show how well a model trained on past sales handles a later market without learning from future transactions.

## Model comparison

MAE is the average absolute miss in dollars. RMSE gives extra weight to large misses. Higher R² means the model explains more of the observed variation within that sample.

| Model | 5-fold MAE | Forward MAE | Validation MAE | Validation RMSE | Validation R² |
|---|---:|---:|---:|---:|---:|
| Random Forest | $82,592 | $70,677 | $71,407 | $94,747 | 0.569 |
| Decision Tree | $84,914 | $76,447 | $71,076 | $96,368 | 0.554 |
| Neural Network | $86,023 | $76,643 | $75,623 | $100,120 | 0.519 |
| Linear Regression | $95,462 | $84,980 | $86,781 | $109,991 | 0.419 |

**Why Random Forest?** We ranked candidates by forward MAE and used five-fold MAE to break ties. The forest led on both measures. The decision tree had a $330 advantage in validation MAE, while the forest had lower validation RMSE. We kept the forest because the selection rule emphasizes performance across years.

![Model performance across folds and time windows](assets/charts/House_22_Results.png)

[Training and tuning](docs/model_training.md) · [Four model findings and neural learning curves](docs/model_findings.md) · [Full results including benchmarks](reports/comparison.csv)

## How large are the errors?

| Test predictor | MAE | RMSE | R² |
|---|---:|---:|---:|
| Random Forest | $76,732 | $102,742 | 0.519 |
| Development median | $123,085 | $150,037 | −0.026 |
| Development mean | $126,643 | $148,430 | −0.004 |

Half the forest estimates missed by about $57,581 or less. Of 44 homes sold for at least $600,000, 43 were underestimated. [Read the error analysis](docs/evaluation_guide.md) before using the prediction screen.

The historical test split has been examined before. A fresh sample with verified listing dates and cost quotes would be needed to estimate present-day accuracy.

## Try a prediction

From the project root in a Python 3.12 virtual environment, run

```bash
python -m pip install -r requirements.txt
python -m streamlit run app/dashboard.py
```

Choose the typical single-family home and request an estimate. The saved model returns **$429,148**. Open the explanation to see how individual fields contribute to the total.

![An example prediction in Streamlit](assets/screenshots/price-prediction.png)

## Data sources

- [Project CSV](data/raw/real_estate.csv) · [House Price Prediction Algorithm — Data Dictionary](data/real-estate-data-dictionary.pdf). The supplied dictionary defines the target in USD, both cost fields as monthly amounts and area in square feet.
- [Related teaching example](https://ichi.nghiatu.com/fr/predire-les-prix-des-maisons-avec-l-apprentissage-automatique-6272629558814). This walkthrough credits Elite Data Science and describes 1,883 properties. The original publisher of the supplied 24-column CSV remains unverified.

[Field definitions](docs/data_dictionary.md) · [Data files and assumptions](data/README.md)
