# Where the estimates miss

[All test metrics](../reports/test.csv) · [Prediction and residual charts](../assets/charts/House_22_Results.png)

For a $400,000 sale with a $360,000 estimate, the residual is +$40,000. Positive values indicate underestimation. A negative average residual of $6,026 means the model estimated about $6,026 too high on average. Opposite misses cancel in this signed figure.

MAE removes the sign before averaging. RMSE squares misses before averaging and taking a square root. On 280 sales, the forest’s $102,742 RMSE exceeds its $76,732 MAE. The median absolute error is $57,581 and the 90th percentile reaches $176,072. These describe a historical group and cannot guarantee an interval for one home.

| Actual price | Sales | MAE | Average residual | Under / over |
|---|---:|---:|---:|---:|
| Below $300k | 78 | $100,917 | −$98,761 | 9 / 69 |
| $300k to below $450k | 98 | $46,323 | −$10,742 | 49 / 49 |
| $450k to below $600k | 60 | $64,373 | +$31,505 | 43 / 17 |
| $600k or above | 44 | $118,441 | +$117,689 | 43 / 1 |

The forest reduces overall MAE by 37.7% relative to predicting the development median. In the $300k–$450k band the median actually edges out the forest at $43,722. Actual price is known only after the sale, so these bands cannot guide live model switching. Grouping by the outcome can itself accentuate regression toward the mean.

A property type is known in advance. The 131 apartments, condos and townhouses had $53,558 MAE versus $97,106 for 149 single-family homes. Check both segment mix and dollar error in any new sample. The historical split has been inspected previously, and the forward windows end in 2016. Verify performance on more recent, independent listings before using it for an offer.
