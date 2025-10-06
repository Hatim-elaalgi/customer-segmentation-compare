# Customer Segmentation Comparison

A small experiment comparing custom implementations of K-Nearest Neighbors (KNN) and Logistic Regression with scikit-learn's implementations for customer segmentation using a clickstream-enhanced dataset.

## What this project does

- Loads `balanced_sample_1000_with_clickstream.csv` (expected in the project root).
- Aggregates customer-level metrics (mean Sales, total Quantity, mean Click_Count, mean Session_Duration_Seconds, mean Discount).
- Creates simple rule-based segments: `high_value_loyal`, `big_spenders`, `frequent_buyers`, and `occasional_buyers`.
- Trains and evaluates two custom models (CustomKNN and CustomLogisticRegression) and compares them to scikit-learn's KNN and Logistic Regression.
- Produces visualizations: a 3D cluster plot, confusion matrices, and bar charts comparing model accuracies.

## Quick start

Prerequisites

- Python 3.8+
- The CSV dataset file `balanced_sample_1000_with_clickstream.csv` placed in the same folder as the script.

Install dependencies:

```powershell
pip install -r requirements.txt
```

Run the script (PowerShell / CMD):

```powershell
python customer_segmentation_comparison.py
```

What to expect

- A 3D scatter showing the customer clusters (Sales, Click_Count, Quantity).
- Confusion matrices and classification reports printed for each model.
- Two bar charts comparing custom vs scikit-learn model accuracies.

## Files

- `customer_segmentation_comparison.py` — main script with custom model implementations and comparison pipeline.
- `balanced_sample_1000_with_clickstream.csv` — dataset (not included). Place it in the project root.
- `requirements.txt` — Python dependencies for easy install.

## Notes & tips

- The custom Logistic Regression uses a multinomial softmax implementation and gradient descent; it is educational rather than production-ready.
- The current segment rules are simple heuristics. For production segmentation use clustering or more advanced feature engineering.
- If plots don't appear (e.g., running on a headless server), either save figures to disk or run locally with a GUI-enabled Python environment.

## Possible improvements (next steps)

- Add unit tests for the custom models (predict behavior, edge cases).
- Tune hyperparameters and add cross-validation for better model comparison.
- Add a small notebook that demonstrates data exploration and interactive plots.

## License

MIT License — feel free to reuse and adapt.

---

If you'd like, I can also add a small `README` section in French to match the script's messages.
