# Engine Oil Health Classification

A four-member student project from the IDEAS-TIH Autumn Internship 2025, ISI Kolkata, guided by Sandip Bhattacharyya.

We compared machine-learning models that sort engine sensor readings into rule-based oil-health categories, and used SHAP to explain the predictions.

> **Important:** The labels come from fixed rules, not laboratory oil tests. The scores show how well the models reproduce those rules. They do not show how well the models predict real oil condition.

## Data

- **Samples:** 19,535
- **Source:** TODO: add the original source and link, and state whether the data is measured or simulated
- **Inputs:** engine RPM, lubrication oil pressure, fuel pressure, coolant pressure, lubrication oil temperature, thermal degradation proxy, engine condition

### How the labels were made

Rules are applied from top to bottom, and the first match sets the label.

| Label | Meaning | Rule | Samples |
|---|---|---|---:|
| 1 | Overheated oil | Oil temperature > 90 °C | 1 |
| 2 | Low oil pressure | Oil pressure < 2.0 | 1,262 |
| 3 | High degradation index | Thermal degradation proxy > 1.05 | 4,784 |
| 4 | Fuel pressure stress | Fuel pressure > 18 | 32 |
| 0 | Normal | No rule matched | 13,456 |

## Models

Logistic Regression, Decision Tree, Random Forest, KNN, SVM, XGBoost, a stacking ensemble and a Keras neural network.

## Results

| Model | Test accuracy | Cross-validation accuracy |
|---|---:|---:|
| Logistic Regression | 1.0000 | 0.9999 |
| Decision Tree | 1.0000 | 1.0000 |
| Random Forest | 1.0000 | 1.0000 |
| SVM | 1.0000 | 0.9999 |
| KNN | 1.0000 | 0.9999 |

**These near-perfect scores are caused by label leakage.** The readings used to create the labels are also model inputs, so the models can relearn the rules. Always predicting "Normal" would already score about 69%.

The internship report lists different scores from an earlier version of the work. The same limitation applies to them.

## Limitations

- No label was checked against measured oil condition.
- The thresholds are project assumptions, not manufacturer limits.
- The "Overheated oil" class has one sample, so it cannot be evaluated.
- SHAP shows what drives the model's output. It does not prove what causes oil to degrade.
- This project must not be used to decide when to change engine oil.

## Next steps

1. Get data with measured oil condition, such as viscosity, oxidation or wear metals.
2. Train on those measurements instead of rule-based labels.
3. Test on engines that were not used in training.
4. Compare every model with the simple rules above.

## Team

- **Baliji Niroop:** domain research, technical interpretation, report preparation
- **Kottu Shyam Sailesh:** feature engineering, model evaluation, visual analytics
- **Tallapaka Vamsi Raghav:** data preprocessing, model implementation, optimisation
- **Vellala Sanjeev Manvith:** data validation, documentation, standards

Roles are from the internship report. Later changes are in the commit history.

## License

MIT. See the license file in this repository.
