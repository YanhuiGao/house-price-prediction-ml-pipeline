![House price prediction](assets/project-banner.png)

# House Price Prediction

[Notebooks & Python scripts](notebooks/README.md) · [Data dictionary (PDF)](data/real-estate-data-dictionary.pdf) · [Streamlit walkthrough](docs/streamlit_walkthrough.md) · [Run locally or in Docker](docs/deployment_guide.md)

How close can a buyer get to the eventual sale price using information available when a home is listed? This project uses 1,883 historical transactions to compare four regression models and turn the selected model into an interactive price estimator.

**Random Forest** had the lowest average absolute error in every forward time window. On 280 historical test sales, its estimates missed by **$76,732 on average**. The largest systematic errors appeared at the low and high ends of the market.

## Key features

- **Two ways to run the same five steps.** Choose the Jupyter notebooks for interactive exploration or the modular Python scripts for command-line runs. Either path covers the full analysis.
- **Reusable preprocessing.** A scikit-learn pipeline converts 22 listing fields into 34 model columns and preserves their order for new predictions.
- **Model comparison.** Test four regressors against two simple benchmarks using shuffled folds and chronological windows. Inspect the neural network’s learning curves for overfitting.
- **Streamlit dashboard.** Explore sales, edit a sample listing, trace its estimate through the trees and compare errors by price and property type.
- **Docker deployment.** Run the four-page app with its saved Joblib pipeline and pinned dependencies. The image build checks a sample prediction and its explanation.

## Data sources

- [Project CSV](data/raw/real_estate.csv) — The supplied dictionary defines the target in USD, both cost fields as monthly amounts and area in square feet.
- [This walkthrough](https://ichi.nghiatu.com/fr/predire-les-prix-des-maisons-avec-l-apprentissage-automatique-6272629558814) credits **Elite Data Science** and describes **1,883 properties**. The original publisher of the supplied 24-column CSV remains unverified.

## Machine learning workflow

![Prepare the sales, build pipelines and validate them two ways. Select and evaluate the model, then run it in Streamlit and Docker.](assets/charts/selection-workflow.png)

### Choose a path through the project

Read down one column. Each row covers the same task in both formats. The notebook path displays intermediate results as you go. The script path lets you run each stage from the project root.

| Step | Jupyter notebook | Python script |
|---|---|---|
| 1 | 01_prepare_sales.ipynb | prepare_sales.py |
| 2 | 02_model_pipelines.ipynb | model_pipelines.py |
| 3 | 03_validate_models.ipynb | validate_models.py |
| 4 | 04_select_model.ipynb | select_model.py |
| 5 | 05_evaluate_holdout.ipynb | evaluate_holdout.py |

To try the app without training, skip to **Run the estimator with Streamlit and Docker**. The dashboard loads the saved forest directly.

## 1. Prepare sales

The 24 source columns serve three purposes. **Price** is the answer we want to predict. **Year sold** lets us check construction dates and put sales in chronological order. The other **22 fields** describe the home, its monthly costs and the surrounding area.

The CSV covers sales from 1993 through 2016. We found no exact duplicates. We excluded one lot larger than 500,000 square feet and 19 homes whose recorded construction year came after their sale year.

We treated blank basement indicators as zero and kept missing wall and roof materials in a separate category. A seeded random split assigned the remaining **1,863 homes** to three groups.

| Sample | Sales | Purpose |
|---|---:|---|
| Development | 1,304 | Explore the data, tune settings and choose a model |
| Validation | 279 | Check the choice on a separate sample |
| Test | 280 | Measure errors for the selected model and benchmarks |

![Development sale prices and the relationship between monthly tax and insurance](assets/charts/inputs.png)

The right-hand plot shows why the two monthly charges need careful interpretation. Their correlation is **0.986** in the development sample. We assume both are available before the sale. The records lack quote dates, so a live application would need to verify that assumption.

## 2. Build model pipelines

### From 22 fields to 34 columns

We keep 19 numeric fields, including monthly property tax and insurance. The other three fields describe exterior walls, roof material and property type. One-hot encoding gives each category its own yes/no column.

| Input | Example | Encoded columns |
|---|---|---:|
| Numeric fields | Living area in square feet | 19 |
| Exterior walls | Brick | 8 |
| Roof | Asphalt | 5 |
| Property type | Single-Family | 2 |
| **Total** | **22 original fields** | **34** |

For example, a single-family home gets a 1 in the single-family column and a 0 in the apartment group column. These binary flags are often called **dummy variables**. The fitted development encoder creates 15 flags in all. Together with 19 numeric inputs, that makes 34 columns.

### What a pipeline does

With separate preprocessing commands, you have to carry the fitted encoder and the column order from training into every prediction. A scikit-learn pipeline keeps those steps together. During cross-validation, each training fold learns its own transformations. Later, one call to `predict()` applies the saved transformations to a new listing.

The usual pattern is **encode → scale when needed → fit a regressor**. Here is a short version of the forest pipeline. From the project root, run `python src/prepare_sales.py` once. Then run the example below to reproduce the first window. Use the seeded training order because a forest samples rows by position.

```python
from src.prepare_sales import numeric, fields, load_partitions, out
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder

sales, _, _ = load_partitions(out)
train = sales[sales.year_sold < 2007]
score = sales[sales.year_sold.between(2007, 2009)]
categories = ["exterior_walls", "roof", "property_type"]
encoder = ColumnTransformer([
    ("numeric", "passthrough", numeric),  # 18 fields from prepare_sales.py
    ("category", OneHotEncoder(handle_unknown="ignore",
                               sparse_output=False), categories),
    ("year", "passthrough", ["year_built"]),
])
forest = RandomForestRegressor(
    n_estimators=200, max_depth=20, min_samples_leaf=20, random_state=1234
)
model = make_pipeline(encoder, forest)
model.fit(train[fields], train.price)
estimates = model.predict(score[fields])
print(round((score.price - estimates).abs().mean()))  # 78289
```

`handle_unknown="ignore"` lets a fold process a category it did not encounter during fitting. That category’s indicator block stays at zero. The Streamlit form offers known categories only.

The trees can split directly on square feet or monthly dollars. Linear regression and the neural network use `StandardScaler` to put inputs on comparable scales. The network also standardizes the target during training and converts predictions back to dollars.

## 3. Validate models

**Will the model work on other homes and in later years?** We use identical splits for every model. The blue blocks supply training records. The green blocks contain the sales used to measure error.

![Five groups take turns being scored. Three chronological runs use only earlier sales for training.](assets/charts/validation-windows.png)

### Five-fold cross-validation

We shuffle the development sales into five groups. Each group takes one turn as the evaluation sample while the remaining four train the model, and we average the five errors.

**Why use five folds?** Every home gets a turn as an unseen example, reducing the influence of a single lucky split.

### Forward time windows

We train on earlier years and predict sales in 2007–09, 2010–12 and 2013–16 in turn. The training history grows at each step, and each of the 719 later sales contributes equally to the combined error.

**Why use time windows?** They show how well a model trained on past sales handles a later market without learning from future transactions.

| Scoring period | Training years | Training sales | Sales scored |
|---|---|---:|---:|
| 2007–09 | 1993–2006 | 585 | 238 |
| 2010–12 | 1993–2009 | 823 | 269 |
| 2013–16 | 1993–2012 | 1,092 | 212 |

The first 585 sales provide training history for the first window. The 719 later sales come from the same 1,304 development records. The 279 validation and 280 test sales stay separate throughout.

### How tuning fits into validation

For the tree, forest and neural network, we compare a fixed configuration with a search over four settings per model. In shuffled validation, five inner folds pick settings within each outer training sample. In chronological validation, earlier two-year blocks from 2001 through 2006 provide the first tuning results. Each subsequent window can use the completed periods that precede it.

For example, the 2010–12 run can use errors from 2007–09 to choose settings. It then fits on all 823 earlier sales and predicts the next 269. Those 269 prices play no role in choosing settings for that run.

## 4. Select the model

We rank candidates by **forward MAE** because the intended task is to estimate prices for later listings. Five-fold MAE breaks ties. We then check all four models on the same 279 reserved validation sales.

MAE is the average absolute miss in dollars. RMSE gives extra weight to large misses. Higher R² means the model explains more of the observed variation within that sample.

| Model | 5-fold MAE | Forward MAE | Validation MAE | Validation RMSE | Validation R² |
|---|---:|---:|---:|---:|---:|
| Random Forest | $82,592 | $70,677 | $71,407 | $94,747 | 0.569 |
| Decision Tree | $84,914 | $76,447 | $71,076 | $96,368 | 0.554 |
| Neural Network | $86,023 | $76,643 | $75,623 | $100,120 | 0.519 |
| Linear Regression | $95,462 | $84,980 | $86,781 | $109,991 | 0.419 |

### Linear regression · Averages can hide large errors

A linear fit assigns one slope to each numeric input. For example, an extra 100 square feet has the same estimated effect across home types unless the model includes an interaction.

![Annual actual and predicted mean prices in each forward window. The linear model underestimates each window on average.](assets/charts/linear-windows.png)

The model underestimated prices by **$37,648**, **$10,867** and **$26,706** on average across the three windows. The gap narrowed in the middle period and widened again in the last. The breaks mark a new fit using the expanded training history.

In 2010 the predicted mean was only **$63** below the actual mean. Yet the average absolute error across those 80 homes was **$76,443**. Overestimates and underestimates cancel in the first figure. MAE counts every miss.

**Next experiment.** Ordinary least squares has few tuning controls. Test a living-area × property-type interaction to let the slope vary by home type. For the closely related tax and insurance fields, a separate Ridge experiment could test how its `alpha` penalty affects coefficient stability.

### Decision tree · A strong validation score with uneven results across years

A tree groups similar homes by asking threshold questions, such as whether the living area exceeds a certain size. A small change near a split can move a home into a leaf with a different average price.

The depth-4 tree had the lowest validation MAE at **$71,076**. Its forward MAE ranged from **$89,479** in the first window to **$68,560** in the last. RMSE gives large misses extra weight. On that measure the tree trailed the forest by $1,621 on the validation sample.

**Next experiment.** Vary `min_samples_leaf` while holding `max_depth` at 4. Larger leaves average more homes together. Track whether that reduces large misses without losing accuracy on less common properties.

### Neural network · When to stop training

The network has hidden layers of 32 and 16 units, an initial learning rate of 0.003 and an L2 penalty of 5. Its forward MAE was **$76,643**, just $196 above the decision tree.

![The scaled training loss keeps falling while internal validation R² weakens after epoch 54.](assets/charts/mlp.png)

In fold 2, internal validation R² peaked at **0.505 at epoch 54**. By epoch 135 it had fallen to 0.467, even as training loss improved from 0.300 to 0.274. The network was fitting the training homes more closely while losing accuracy on its internal validation sample. Early stopping restored the best weights.

**Next experiment.** Shorten `n_iter_no_change` from 80 to 40 with other settings fixed to test whether training can finish sooner. To address overfitting, test a narrower layer or a stronger `alpha` penalty separately. Repeat with several random seeds to see whether the improvement holds.

### Random forest · Why it won

The forest averages predictions from 200 trees. If one tree changes its estimate sharply near a split, other trees can soften the jump. The selected configuration allows up to 20 levels per tree and requires at least 20 training examples per leaf.

| Forward MAE | 2007–09 | 2010–12 | 2013–16 |
|---|---:|---:|---:|
| Random Forest | **$78,289** | **$67,901** | **$65,655** |
| Decision Tree | $89,479 | $71,131 | $68,560 |
| Neural Network | $87,085 | $74,833 | $67,215 |
| Linear Regression | $87,880 | $86,618 | $79,648 |

The forest led every window and had the lowest shuffled MAE. The decision tree’s $330 advantage on the separate validation sample was small relative to the forest’s **$5,769 advantage in forward MAE**. We kept the forest and saved the fitted encoder and estimator together with **Joblib**.

**Next experiment.** The fixed forest scored $70,677 in forward MAE, ahead of the tuning search at $71,639. Try intermediate leaf sizes with `max_depth` fixed. Compare errors on uncommon homes and the overall forward MAE before reducing the smoothing effect of large leaves.

## 5. Evaluate prediction errors

**Where does the estimate become less reliable?** We applied the saved forest and both constant benchmarks to the same 280 test sales.

| Test predictor | MAE | RMSE | R² |
|---|---:|---:|---:|
| Random Forest | $76,732 | $102,742 | 0.519 |
| Development median | $123,085 | $150,037 | −0.026 |
| Development mean | $126,643 | $148,430 | −0.004 |

The forest reduced MAE by **37.7%** relative to the median benchmark. Half the predictions missed by about **$57,581 or less**. The worst 10% missed by roughly **$176,072 or more**.

### Where do the misses occur?

![Residuals for 280 test sales. Low-priced homes tend to fall below zero and high-priced homes above it.](assets/charts/test-price-errors.png)

Each dot represents one sale. Subtract the estimate from the sale price to get the residual. A home that sold for $400,000 against a $360,000 estimate has a **+$40,000 residual**. It sits above zero because the model priced it too low.

| Actual price | Sales | MAE | Overestimated | Underestimated |
|---|---:|---:|---:|---:|
| Below $300,000 | 78 | $100,917 | 69 | 9 |
| $300,000 to below $450,000 | 98 | $46,323 | 49 | 49 |
| $450,000 to below $600,000 | 60 | $64,373 | 17 | 43 |
| $600,000 and above | 44 | $118,441 | 1 | 43 |

Across all 280 homes, the forest estimated about **$6,026 too high** on average. That small net bias hides opposite errors at the extremes. Estimates tend to cluster near the middle, a pattern consistent with averaging prices within leaves and across trees. These bands use actual sale prices, so they help diagnose errors only once the sale is complete.

### What can a buyer check before a sale?

Property type is available at listing time. The 131 apartments, condos and townhouses had **$53,558 MAE**. For the 149 single-family homes it was **$97,106**. The overall error understates the average miss for a single-family listing.

The data end in 2016 and the historical test split has been inspected before. A useful next check would pair recent sales with dated tax and insurance quotes, then measure errors separately for each home type.

## Run the estimator with Streamlit and Docker

The app loads `models/listing_forest.joblib` and checks its file digest. The dashboard reads saved data and evaluation tables. Only the prediction page runs the forest on new inputs.

| Screen | Try it |
|---|---|
| Data Overview | Trace the 1,883 source records through cleaning and splitting. |
| Data Exploration | Filter by property type and compare monthly tax with price. |
| Price Prediction | Edit one of three listings and inspect the contributions to its estimate. |
| Model Performance | Switch between price bands and property types to see how the error changes. |

### Run locally

From the project root in a Python 3.12 virtual environment, run

```bash
python -m pip install -r requirements.txt
python -m streamlit run app/dashboard.py
```

### Run in Docker

The image packages the dashboard, model, six data tables and runtime libraries. During the build, a sample prediction checks that 22 inputs become 34 columns and that the explanation adds up.

```bash
docker build -t house:listing .
docker run --rm -p 127.0.0.1:8501:8501 house:listing
```

Open `http://localhost:8501` and select the typical single-family home. With monthly tax of $442 and insurance of $135, the forest estimates **$429,148**. The explanation starts at the average tree root of $424,041 and shows how the splits add a net $5,107. The bars describe the model’s calculation. They cannot tell you how much a renovation would add to a sale price.

![Streamlit prediction and contributions for the typical single-family example](assets/screenshots/price-prediction.png)
