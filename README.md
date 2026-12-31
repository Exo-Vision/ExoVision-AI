# ExoVision AI

> A machine learning project that integrates NASA's Kepler, K2, and TESS observations to classify exoplanet candidates

A project built for the **NASA Space Apps Seoul 2025 Hackathon**.

![ExoVision project cover](docs/images/presentation/01-exovision-cover.png)

We integrated data from three different space telescopes into a single trainable form and built a hierarchical classification system that labels each observed object as `CONFIRMED`, `FALSE POSITIVE`, or `CANDIDATE` based on its physical properties.

## Background

In exoplanet survey data, `CANDIDATE` is not an ordinary ground-truth class. It is an intermediate label whose final status has not been settled, so the same object can later become `CONFIRMED` or `FALSE POSITIVE` after follow-up validation.

In other words, `CANDIDATE` is an uncertain set that mixes the traits of confirmed planets and false positives, and its true value cannot be fully known from the current data alone. Because of this, a single 3-class model had limits in separating the three classes reliably.

ExoVision AI splits the problem into two stages.

1. First classify `CONFIRMED` and `FALSE POSITIVE`, whose status is clear
2. When the first model's confidence is low, use a separate model to decide whether the object is a `CANDIDATE`

![Confidence-based two-stage classification pipeline](docs/images/figures/two-stage-pipeline.png)

![The problem in exoplanet discovery and why the project is needed](docs/images/presentation/02-problem-and-need.png)

## Goals

- Unify the structure and units of the Kepler, K2, and TESS data under one standard
- Fill large-scale missing values by combining physical laws with data-driven estimation
- Create physics-based derived features that are meaningful for exoplanet classification
- Build a stable classification model while suppressing overfitting
- Design a hierarchical inference structure that accounts for the uncertain nature of the `CANDIDATE` label
- Serve the trained models through an API so that a web service can use them

![ExoVision's core missions and service direction](docs/images/presentation/03-core-missions.png)

## Key Challenges

### 1. Heterogeneous observation data

The three missions differed not only in column names but also in units and measurement methods.

| Dataset | Characteristics |
| --- | --- |
| Kepler | Long-validated data with rich stellar and planetary properties |
| K2 | Kepler's follow-up mission, but with some differences in column structure and units |
| TESS | Still observing today, with many candidates and some key properties missing |

Considering data size, completeness, and validation period, we chose the Kepler format as the integration standard and converted K2 and TESS to the same schema.

### 2. Large-scale missing values

Right after integration, the data contained `90,142` missing values in total, about `15.13%`. Simple mean imputation can break the physical relationships of celestial bodies, so we handled them in the following order.

```text
Physics-based calculation
        ↓
Machine learning regression
        ↓
Conditional statistical estimation
```

### 3. The uncertain CANDIDATE label

`CANDIDATE` is not a misclassified final label but a state awaiting follow-up observation. Treating it as the same kind of ground truth as `CONFIRMED` and `FALSE POSITIVE` blurs the boundaries between classes and lowers overall performance.

## Data Integration

We used three observation datasets from the NASA Exoplanet Archive.

| Source | Samples | Share |
| --- | ---: | ---: |
| Kepler | 9,564 | 45.0% |
| K2 | 4,004 | 18.8% |
| TESS | 7,703 | 36.2% |
| **Total** | **21,271** | **100%** |

The final label distribution is as follows.

| Class | Samples | Share |
| --- | ---: | ---: |
| CANDIDATE | 8,592 | 40.4% |
| FALSE POSITIVE | 6,329 | 29.8% |
| CONFIRMED | 6,328 | 29.7% |
| REFUTED | 22 | 0.1% |

![Mission mix by label after integrating the three datasets](docs/images/figures/data-composition.png)

### Schema and unit unification

- Mapped columns with the same physical meaning to Kepler-based names
- Converted each dataset's label scheme into a common class scheme
- Converted K2 transit depth from `%` to `ppm`
- Added an identifier for the data source
- Removed columns that were duplicated, or that had an excessively high missing rate and little information

## Missing Value Handling

### Physics-based calculation

Missing values were first computed from the physical relationships between measurements.

- Semi-major axis from Kepler's third law
- Stellar mass and surface gravity from Newton's law of gravitation
- Transit depth from the area ratio of the planet and stellar radii
- Impact parameter from orbital geometry
- Insolation flux from the inverse-square law
- Planetary equilibrium temperature from radiative equilibrium

This step filled `13,463` missing values across 7 key features.

### Machine learning regression

Values that are hard to compute from physical formulas alone were estimated from related features with a Random Forest Regressor.

- Planet radius
- Stellar effective temperature
- Transit duration

### Conditional statistical estimation

Values whose distribution depends on conditions, such as orbital eccentricity, were estimated from related information such as the period. Values that are hard to compute directly, such as stellar metallicity and age, were filled by taking the data source and distribution into account.

### Preprocessing results

| Item | Before | After | Improvement |
| --- | ---: | ---: | ---: |
| Total missing values | 90,142 | 19,967 | 77.8% reduction |
| Missing rate | 15.13% | 3.76% | 75.2% reduction |

![Missing values before and after preprocessing, with the reconstruction order](docs/images/figures/missing-values.png)

The final integrated dataset has `21,271` samples and `25` cleaned columns.

![Integrating the Kepler, K2, and TESS data and restoring missing values](docs/images/presentation/04-data-integration.png)

## Feature Engineering

We added 10 physically meaningful derived features to the basic planetary, stellar, and orbital properties, for a total of 29 features used in training.

| Derived feature | Meaning |
| --- | --- |
| Planet–Star Ratio | Size ratio of the planet to its star |
| Orbital Energy | Energy representation based on the inverse of the semi-major axis |
| Transit Signal | Signal strength combining transit depth and duration |
| Stellar Density | Density based on stellar mass and radius |
| Planet Density Proxy | Density proxy based on planet radius and orbital distance |
| Log Period | Log feature that reduces the skewness of orbital period |
| Log Depth | Log feature that reduces the skewness of transit depth |
| Log Insolation | Log feature that reduces the skewness of insolation flux |
| Orbit Stability | Orbital feature combining eccentricity and impact parameter |
| Transit SNR | Approximation of the transit signal-to-noise ratio |

## Modeling Process

Experiments focused on tree-based models, which are strong on tabular data.

- Random Forest
- Extra Trees
- Gradient Boosting
- XGBoost
- LightGBM
- CatBoost
- Soft Voting Ensemble

Rather than simply choosing the most complex model, we checked cross-validation together with the gap between training and test performance. We also tried PCA and removing highly correlated features, but performance dropped as physically meaningful information was lost.

In the end, CatBoost with strong regularization separated the two clearly labeled classes most reliably.

## Final 2-Model Architecture

```mermaid
flowchart TD
    A["Observation data input"] --> B["Model 1: Confirmed vs False Positive"]
    B --> C{"Confidence ≥ 0.96"}
    C -->|Yes| D["Return Model 1 result"]
    C -->|No| E["Model 2: Candidate detection"]
    E -->|Candidate| F["Return CANDIDATE"]
    E -->|Not Candidate| D
```

### Model 1: Confirmed vs False Positive

- Algorithm: CatBoost
- Test Accuracy: **89.49%**
- 5-Fold CV: **89.51% ± 0.55%**
- Train–Test Gap: **1.04%p**

### Model 2: Candidate Detection

- Algorithm: CatBoost + XGBoost + LightGBM Voting Ensemble
- Test Accuracy: **74.39%**
- Train–Test Gap: **1.98%p**

### Integrated System

- 3-Class Accuracy: **70.86%**
- Confidence Threshold: **0.96**
- Share decided directly by Model 1: **22.8%**

| Class | Documented classification performance |
| --- | ---: |
| CONFIRMED | 73.58% |
| FALSE POSITIVE | 75.29% |
| CANDIDATE | 65.58% |

![Accuracy by stage and per-class performance of the combined system](docs/images/figures/model-results.png)

![Performance of the 2-stage classification model and key insights](docs/images/presentation/05-model-results.png)

## Model Interpretation

Combining the importance scores of the three models, the following features had the largest influence on classification.

| Rank | Feature | Importance | Interpretation |
| ---: | --- | ---: | --- |
| 1 | Planet radius | 13.68% | A key indicator directly tied to the size of the transit signal |
| 2 | Declination | 8.06% | Reflects observation position and per-mission observation bias |
| 3 | Stellar metallicity | 6.26% | A stellar property related to the likelihood of planet formation |
| 4 | Planet–star size ratio | 5.87% | A physical ratio that affects transit depth |
| 5 | Planet density proxy | 5.24% | Combined information on planet size and orbital distance |

## AI Service

We implemented a FastAPI-based inference API so that other services can use the trained models.

- Beginner Mode: enter only 5 key values, and the remaining features are filled in automatically
- Expert Mode: enter all 29 values used by the model directly
- Exoplanet status prediction API
- Per-mission and combined data statistics API
- Health check that reports whether the models are loaded
- API documentation with Swagger and ReDoc

![Input modes for beginners and experts](docs/images/presentation/06-beginner-expert-modes.png)

## Results Summary

- Integrated **21,271 samples** from Kepler, K2, and TESS
- Standardized column names, units, and label schemes across datasets
- Missing values reduced from **90,142 to 19,967**, a 77.8% reduction
- Designed 10 derived features reflecting astrophysical relationships
- **89.49%** accuracy on CONFIRMED vs FALSE POSITIVE binary classification
- 5-fold cross-validation of **89.51% ± 0.55%**
- Overfitting gap reduced to **1.04%p**
- Implemented a confidence-based 2-model pipeline that handles CANDIDATE separately
- Implemented a FastAPI-based inference interface for beginners and experts

## Limitations

- `CANDIDATE` is an intermediate state rather than a final verdict, so its true value is hard to learn fully from the current features
- About 3.76% of values remain missing even after integration
- Some derived features contain extreme outliers
- Domain bias exists due to differences in observation range and measurement methods between telescopes
- Definitive exoplanet confirmation requires spectroscopic analysis, raw light curves, and follow-up observation data such as ExoFOP and TFOP
- This model is a tool that supports observation prioritization and does not replace astronomical confirmation

## Future Work

- Experiment with 1D CNN and Transformer models on light curve time series
- Add spectroscopic and follow-up observation data
- Apply active learning to validate highly uncertain samples first
- Explore per-telescope domain adaptation
- Compare MICE- and KNN-based missing value imputation
- Improve evaluation with per-class recall and uncertainty calibration

## Tech Stack

- Python 3.11
- Pandas
- NumPy
- Scikit-learn
- XGBoost
- LightGBM
- CatBoost
- Matplotlib
- Seaborn
- FastAPI
- Pydantic
- Uvicorn
- Joblib

## Repository Structure

```text
ExoVision-AI/
├── ai-service/          # FastAPI-based model inference service
├── data_preprocessing/  # Data integration and missing value handling
├── datasets/            # Raw, integrated, and preprocessed data
├── docs/                # Analysis and detailed project documents
├── model/               # Trained models and configuration
├── model_code/          # Final hierarchical classification model
└── trial/               # Model and preprocessing experiment logs
```

## Detailed Documents

- [Exoplanet classification pipeline](docs/EXOPLANET_PIPELINE_README.md)
- [AI model key points](docs/ai.md)
- [Full project presentation](docs/프로젝트_종합_발표자료.md)

## Potential Applications

ExoVision AI does not aim to be a system that gives the final verdict on whether an object is an exoplanet. It aims to be a decision-support system that picks out, from large-scale observation data, the targets most worth follow-up observation.

Using the model's confidence and candidate detection results, limited telescope time can be allocated to high-priority candidates, and the set of targets that researchers need to review further can be narrowed.

---

**NASA Space Apps Seoul 2025 Hackathon · Team Exo-Vision**
