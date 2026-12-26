# Four screens from data to a decision

[Launch instructions](deployment_guide.md) · [Model findings](model_findings.md)

## 1. Data Overview

Start with the counts and field roles. The app shows the source profile and cleaned split sizes. Inspect development rows to see the difference between a sale price and a monthly charge.

![Data overview](../assets/screenshots/data-overview.png)

## 2. Data Exploration

Filter by home type or price, change the histogram bins and compare monthly tax with sale price. The charts use development sales. Watch how the distribution changes with the filters. The fitted model stays fixed.

![Exploration controls and charts](../assets/screenshots/data-exploration.png)

## 3. Price Prediction

Select a sample and submit the form. The three estimates are $322,773 for the apartment group, $429,148 for the typical house and $577,841 for the larger house. Enter both tax and insurance as monthly whole dollars.

![Price prediction and explanation](../assets/screenshots/price-prediction.png)

For the typical house, the average tree root starts at $424,040.59. Following the chosen branches adds about $5,107.37. Each split credits its child-minus-parent change to the input used there. Averaging over 200 trees and merging one-hot columns gives 22 contributions. Expand the detail to inspect all fields. Totals use unrounded numbers.

Try the larger house and change living area to 4,000 square feet, then monthly tax to $500, then monthly insurance to $120. The three successive estimates are $566,476, $534,304 and $410,351. This sensitivity exercise can create unusual combinations. Changing the quote alone does not make a property lose value.

## 4. Model Performance

Compare the forest with constant predictions. Switch the error grouping from sale price to property type. Return to the prediction page to find the last successful estimate in the same session.

![Model comparison and test diagnostics](../assets/screenshots/model-performance.png)
