# Data Dictionary — Smart Agriculture DSS

## crop_recommendation.csv

| Column      | Type    | Range         | Unit     | Description                                      |
|-------------|---------|---------------|----------|--------------------------------------------------|
| N           | float   | 0 – 140       | kg/ha    | Nitrogen content ratio in the soil               |
| P           | float   | 5 – 145       | kg/ha    | Phosphorous content ratio in the soil            |
| K           | float   | 5 – 205       | kg/ha    | Potassium content ratio in the soil              |
| temperature | float   | 8 – 44        | °C       | Mean ambient air temperature                     |
| humidity    | float   | 14 – 100      | %        | Relative humidity of air                         |
| ph          | float   | 3.5 – 9.5     | —        | Soil pH (acidity/alkalinity)                     |
| rainfall    | float   | 20 – 300      | mm       | Average annual rainfall                          |
| label       | string  | 22 categories | —        | Target crop class (rice, maize, coffee, …)       |

**Records**: 2,200 (100 per crop class)  
**Generation**: Synthetic — Gaussian distributions around agronomically validated crop-specific means from FAO and peer-reviewed soil science literature.

---

## crop_yield.csv

| Column        | Type    | Range     | Unit    | Description                                      |
|---------------|---------|-----------|---------|--------------------------------------------------|
| N             | float   | 0 – 140   | kg/ha   | Nitrogen (same as above)                         |
| P             | float   | 5 – 145   | kg/ha   | Phosphorous                                      |
| K             | float   | 5 – 205   | kg/ha   | Potassium                                        |
| temperature   | float   | 8 – 44    | °C      | Mean temperature                                 |
| humidity      | float   | 14 – 100  | %       | Relative humidity                                |
| ph            | float   | 3.5 – 9.5 | —       | Soil pH                                          |
| rainfall      | float   | 20 – 300  | mm      | Annual rainfall                                  |
| crop_code     | int     | 0 – 21    | —       | Ordinal encoding of crop label                   |
| yield_tons_ha | float   | 0.5 – 12  | t/ha    | Predicted crop yield in metric tons per hectare  |

**Records**: 2,200  
**Yield formula**: `base_yield + 0.02·N + 0.005·rainfall - 0.03·|temperature-25| + ε`  
where ε ~ N(0, 0.3) and base yields are crop-specific constants derived from FAOSTAT averages.

---

## Preprocessing Rationale

### Missing Value Imputation
Median imputation is preferred over mean for numerical features because it is robust to skewed distributions and residual outliers. Mode imputation is applied to categorical columns.

### Outlier Treatment
IQR-based Winsorisation (capping at Q1 − 1.5·IQR / Q3 + 1.5·IQR) is chosen over removal to preserve the full 2,200-row dataset and avoid class imbalance artefacts. This is a standard approach in agricultural data preprocessing (Kaur & Kang, 2016).

### Feature Scaling
`StandardScaler` (zero-mean, unit-variance) is applied for KMeans clustering and Linear Regression, which are distance- and magnitude-sensitive. The Decision Tree is scale-invariant but is trained on scaled features for consistency and GUI reuse.

### Train/Test Split
80:20 stratified split ensures proportional representation of all 22 crop classes in both training and test partitions, preventing class leakage bias.
