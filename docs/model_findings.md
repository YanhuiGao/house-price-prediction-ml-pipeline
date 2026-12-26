# What the four models learned

[Comparison table](../reports/comparison.csv) · [Fold details](../reports/selected_folds.csv)

**Linear regression.** The simplest fit averaged $95,462 MAE across shuffled folds. It underestimated prices on average in each forward window, by $37,648, $10,867 and $26,706. A single linear slope can miss interactions between size, home type and location. Closely correlated cost inputs also make individual slopes difficult to interpret.

**Decision tree.** Its $71,076 validation MAE was the lowest on that sample. Its forward MAE reached $89,479 in the earliest window. A split near a threshold can send two similar homes to different leaves. Leaf size and depth are the first controls to inspect for a noisy tree.

**Random forest.** Averaging 200 trees brought forward MAE below every other family in each period. The five-fold training-to-evaluation MAE gap still averaged $9,838. Larger leaves smooth noisy estimates but can pull expensive properties toward the middle. This matters in the [tail analysis](evaluation_guide.md).

**Neural network.** A 32 and 16 unit network with L2 penalty 5 and initial learning rate 0.003 recorded $76,643 forward MAE. The smaller network and alternative penalty and learning-rate settings in the search did not earn a better policy rank.

![Training loss and internal validation score](../assets/charts/mlp.png)

In shuffled fold 2, the internal validation R² peaked near 0.505 at epoch 54. By epoch 135 it had fallen to about 0.467 while training loss fell from 0.300 to 0.274. The network kept improving on its training examples as its internal predictions worsened. This is evidence of overfitting in that run. Early stopping restored the best weights.

The two curves have different units. Compare their direction over time. This internal score controls stopping, while the outer fold estimates generalization. To investigate further, vary width or L2 one at a time and repeat across seeds. [Epoch records](../reports/learning_curves.csv)
