# What can we know at listing time?

The target is the transaction price. We assume that a buyer can access the property tax and a comparable home insurance quote before the transaction. The dataset records monthly amounts without quote timestamps. A fee computed from the eventual sale price would leak the answer. Confirm provenance and timestamps before real use.

![Development prices and monthly costs](../assets/charts/inputs.png)

Across 1,304 development homes, monthly property tax and insurance have a Pearson correlation of **0.986**. They convey much of the same information. That can make linear coefficients unstable and split tree contributions between nearly interchangeable fields. Correlation alone cannot establish when a cost became available.

## Clean the records

The [preparation rules](../src/prepare_sales.py) check exact duplicates (none), exclude one lot above 500,000 square feet and remove 19 sales dated before construction. The lot rule narrows the intended population and could exclude a legitimate large property.

A blank basement flag becomes zero, an assumption that may misclassify some homes. Missing roof and wall types get an explicit Missing category. Fixed mappings standardize labels and pool uncommon materials. Review the mapping before applying it to another region.

## Encode within each training split

Each row carries 19 numbers and three category labels. The development encoder produces eight wall, five roof and two property-type indicators. A single-family home has a 1 in its home-type column and a 0 in the other. Together the 15 indicators and 19 numbers give 34 inputs to the forest.

The fold encoder ignores an unseen category by returning zeros in its block. The interactive form limits choices to known labels. [Inspect the encoded names](../reports/study.json).
