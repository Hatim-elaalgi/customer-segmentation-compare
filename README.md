# Customer Segmentation — Custom vs scikit-learn

An educational comparison: **K-Nearest Neighbors** and **multinomial Logistic Regression**
implemented from scratch in NumPy, evaluated against scikit-learn's versions of the same
algorithms on a customer-segmentation task built from e-commerce clickstream data.

The point is not to beat scikit-learn — it is to write the algorithms by hand and see how close
they land.

---

## What it does

1. Loads `balanced_sample_1000_with_clickstream.csv` (999 orders, included in this repository)
2. Aggregates to **customer level** — mean Sales, total Quantity, mean Click_Count, mean
   Session_Duration_Seconds, mean Discount
3. Assigns each customer a segment with a rule
4. Trains `CustomKNN` and `CustomLogisticRegression`, plus scikit-learn's `KNeighborsClassifier`
   and `LogisticRegression`
5. Reports confusion matrices, classification reports and accuracy comparisons, with a 3D cluster
   plot

## The segmentation rule

`create_customer_segments()` is a two-variable decision rule, not a clustering algorithm:

| Segment | Condition |
|---|---|
| `high_value_loyal` | `Sales > 200` **and** `Click_Count > 30` |
| `big_spenders` | `Sales > 200` only |
| `frequent_buyers` | `Click_Count > 30` only |
| `occasional_buyers` | neither |

**This matters for interpreting the accuracy figures.** The labels are a deterministic function of
two of the five input features, so both classifiers are learning to recover an axis-aligned
threshold rule they are handed the inputs for. High accuracy here means "the model recovered the
rule", not "the model discovered real customer segments". Genuine segmentation would need
clustering (k-means, DBSCAN, hierarchical) over unlabelled data.

## The from-scratch implementations

### `CustomKNN`

Brute-force KNN: Euclidean distance to every training point, `argsort` for the k nearest, majority
vote via `max(set(labels), key=labels.count)`. Default `k=5`.

Ties are broken by whichever label `set()` happens to yield first — non-deterministic in principle,
though rarely visible with k=5 and four classes.

Complexity is O(n_train × n_test) with no indexing structure. Fine at this scale (a few hundred
customers); scikit-learn uses a KD-tree or ball-tree, which is the main implementation difference.

### `CustomLogisticRegression`

True **multinomial softmax** regression trained by batch gradient descent — not one-vs-rest.

```
z      = X @ W + b
y_pred = softmax(z)
dz     = y_pred - y_onehot
dW     = (1/n) X.T @ dz
db     = (1/n) sum(dz)
W     -= lr * dW ;  b -= lr * db
```

Defaults: `learning_rate=0.01`, `n_iterations=1000`.

Two details worth noting:

- **The softmax is numerically stabilised** — `exp(z - max(z, axis=1, keepdims=True))` subtracts the
  row max before exponentiating, preventing overflow. Easy to omit, and a common source of `nan`.
- **Weights initialise to zero**, which is correct here — softmax regression is convex, so unlike a
  neural network there is no symmetry to break.

The gradient is the clean cross-entropy-with-softmax form, `y_pred − y_true`, requiring no explicit
derivative chain.

Differences from scikit-learn: no regularisation (sklearn applies L2 with `C=1.0` by default), no
convergence check (a fixed 1000 iterations), and plain gradient descent rather than lbfgs. Expect
the custom version to land slightly behind, mostly for those reasons.

## Data

`balanced_sample_1000_with_clickstream.csv` — 999 e-commerce orders, 18 columns:

| Group | Columns |
|---|---|
| Order | `Order_Date`, `Time`, `Aging`, `Order_Priority`, `Payment_method` |
| Customer | `Customer_Id`, `Gender`, `Device_Type`, `Customer_Login_type` |
| Product | `Product_Category`, `Product` |
| Transaction | `Sales`, `Quantity`, `Discount`, `Profit`, `Shipping_Cost` |
| Clickstream | `Session_Duration_Seconds`, `Click_Count` |

Only five aggregates are used as features. The rest — gender, device type, product category,
payment method, profit — are available but unused, and are the obvious place to start if you want
to extend the experiment.

## Quickstart

```bash
pip install -r requirements.txt
python customer_segmentation_comparison.py
```

Requires Python 3.8+. Dependencies: numpy ≥1.21, pandas ≥1.3, scikit-learn ≥1.0, matplotlib ≥3.4,
seaborn ≥0.11.

### Output

- 3D scatter of customers over Sales × Click_Count × Quantity, coloured by segment
- Confusion matrix and classification report per model
- Two bar charts, custom vs scikit-learn accuracy

Plots are shown interactively with `plt.show()`. On a headless machine either run locally, or set
the `Agg` backend and save to disk:

```python
import matplotlib
matplotlib.use("Agg")
```

## Files

| File | Contents |
|---|---|
| `customer_segmentation_comparison.py` | Everything — custom models, segmentation, plotting, `main()` |
| `balanced_sample_1000_with_clickstream.csv` | The dataset (**included**, 999 rows) |
| `requirements.txt` | Dependencies |

### Script structure

| Symbol | Line | Role |
|---|---|---|
| `CustomKNN` | 12 | From-scratch KNN |
| `CustomLogisticRegression` | 41 | From-scratch multinomial softmax |
| `create_customer_segments` | 87 | The labelling rule |
| `prepare_features` | 97 | Customer-level aggregation |
| `plot_confusion_matrix` | 109 | |
| `plot_3d_clusters` | 119 | |
| `plot_model_comparison` | 230 | |
| `main` | 249 | Pipeline |

## Known limitations

**No methodology beyond a single split.** No cross-validation, no repeated runs, no fixed random
seed — accuracy figures vary between runs.

**Labels are derived from the features.** See [the segmentation rule](#the-segmentation-rule); this
is a rule-recovery task, not segmentation.

**No feature scaling.** `Sales` (hundreds), `Session_Duration_Seconds` (hundreds) and `Discount`
(0–1) live on wildly different scales. This hurts **KNN specifically**, because Euclidean distance
is dominated by whichever feature has the largest range — `Discount` is effectively ignored. Adding
`StandardScaler` is the single highest-value change to this experiment.

**No hyperparameter tuning.** `k=5`, `lr=0.01` and 1000 iterations are fixed.

**No tests.**

## Possible extensions

- Standardise features before fitting — expect the KNN comparison to change materially
- Add k-fold cross-validation and a fixed seed
- Replace the rule with actual clustering (k-means, DBSCAN) and compare the segments found
- Use the unused columns: gender, device type, product category, payment method
- Sweep `k` for KNN and the learning rate for logistic regression
- Unit-test the custom models against sklearn on synthetic data with a known answer

## License

MIT.
