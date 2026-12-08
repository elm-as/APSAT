<div align="center">

# APSAT - Airline Passenger Satisfaction: Data Audit, Survey vs Booking Predictors and Service Priorities
### 103,905 Survey Answers, Planted Errors, Logistic Regression vs LightGBM on Three Feature Sets, Key Drivers per Segment and the Cost of Delays

<br/>

![Data](https://img.shields.io/badge/Data-Airline%20Passenger%20Satisfaction-0F2942?style=flat-square)
![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=flat-square&logo=python&logoColor=white)
![Models](https://img.shields.io/badge/Models-Logistic%20%7C%20LightGBM-0F766E?style=flat-square)
![Survey](https://img.shields.io/badge/AUC%20with%20ratings-0.996-B91C1C?style=flat-square)
![Booking](https://img.shields.io/badge/AUC%20booking%20data%20only-0.868-0F766E?style=flat-square)
![Charter](https://img.shields.io/badge/Charter-ELMAS.md%20Compliant-0F766E?style=flat-square)
![License](https://img.shields.io/badge/License-MIT-64748B?style=flat-square)

<br/>

**Which services make airline passengers satisfied, and can satisfaction be predicted? Before answering, this project cleans a file with planted errors, separates what the airline knows from what the questionnaire says, and checks whether the data behave like a real survey.**

</div>

<br/>

<table align="center">
<tr>
<td align="center"><h2>1.00 → 0.20</h2><sub>mean correlation between ratings, raw file vs cleaned</sub></td>
<td align="center"><h2>0.996</h2><sub>LightGBM AUC with the survey ratings</sub></td>
<td align="center"><h2>0.868</h2><sub>LightGBM AUC with booking and flight data only</sub></td>
<td align="center"><h2>38%</h2><sub>passengers in a segment × wifi level that is ≤ 1% or ≥ 99% satisfied</sub></td>
<td align="center"><h2>-12 pts</h2><sub>satisfied share, on time vs 16-60 min late</sub></td>
</tr>
</table>

---

## Table of Contents

1. [Problem & Protocol](#problem--protocol)
2. [Key Contributions](#key-contributions)
3. [Tech Stack](#tech-stack)
4. [System Architecture](#system-architecture)
5. [Data Dictionary & Audit](#data-dictionary--audit)
6. [Models & Hyperparameters](#models--hyperparameters)
7. [Mathematical Formulation](#mathematical-formulation)
8. [Results](#results)
9. [Visual Evidence & Interactive Dashboard](#visual-evidence--interactive-dashboard)
10. [Quickstart & Reproduction](#quickstart--reproduction)
11. [Project Structure](#project-structure)
12. [Scientific Conclusion](#scientific-conclusion)
13. [Roadmap](#roadmap)
14. [FAQ](#faq)
15. [Author](#author)

---

## Problem & Protocol

An airline asks passengers to rate 14 services from 1 to 5 and whether they were satisfied overall. Two questions follow: which services drive satisfaction, and can it be predicted? The data are the **Airline Passenger Satisfaction** survey published on Kaggle (train split), in a teaching copy where a few errors were planted. The dataset page does not name the airline or describe how the survey was collected.

- **Audit first.** Values outside their valid range, unknown labels and missing answers are counted and removed; missing arrival delays are filled with the departure delay; a rating of 0 means "not applicable" and is treated as missing, not as a low score.
- **Three feature sets.** Survey ratings + profile; survey ratings only; booking and flight data only (gender, loyalty, age, trip purpose, cabin, distance, delays), which an airline knows without the questionnaire.
- **Models.** L2 logistic regression and LightGBM, stratified 5-fold cross-validation.
- **Segments.** Business trip in Business class (47,501 passengers), business trip in Economy or Eco Plus (24,145), personal trip (32,247).
- **Drivers.** Per segment: log-odds per rating point from a logistic regression, and the change in the predicted satisfied share if every passenger gave one more point to a service (LightGBM, capped at 5).
- **Consistency check.** Satisfaction rate in every (segment, rating, level) cell, to see whether the answers look like a real survey.

---

## Key Contributions

| Component | Implementation | Impact |
|---|---|---|
| **Anomaly Audit** | Range checks on ratings, distance and delays, label checks on categories, counted removals and repairs | One planted row no longer turns every correlation into 1.00 |
| **"Not Applicable" Handling** | Rating 0 kept as missing with an indicator | 15,930 answers stop being read as the worst score |
| **Survey vs Booking Split** | Same models with and without the questionnaire ratings | Separates explaining an answer from predicting it |
| **Deterministic-Cell Scan** | Satisfaction rate per segment × rating level | Shows that 38% of passengers have an almost fixed answer given two fields |
| **Segment Drivers** | Logistic effects, one-point uplift simulation, importance vs current score | Turns ratings into service priorities per customer type |

---

## Tech Stack

| Layer | Tools |
|---|---|
| **Language & Shell** | Python 3.10+, PowerShell (`run.ps1`) |
| **Data** | `pandas`, `numpy`, `openpyxl` |
| **Models** | `scikit-learn` (imputer with missing flags, scaler, logistic regression, stratified folds, metrics), `lightgbm` |
| **Visualization** | `matplotlib` (300 DPI PNG), `plotly` (HTML dashboard) |
| **Notebook** | `jupyter`, `nbconvert` |
| **Testing** | `pytest` (10 tests: impossible values, audit counts and delay repair, "not applicable" ratings, booking set without ratings, rating-cell flags, uplift simulation, `ELMAS.md` AST audit) |

---

## System Architecture

```mermaid
flowchart LR
    A["Workbook, Data sheet (103,905 answers)"] --> B["Audit: ranges, labels, missing values"]
    B --> C["103,893 clean answers, rating 0 = not applicable"]
    C --> D["Survey ratings + profile"]
    C --> E["Survey ratings only"]
    C --> F["Booking and flight data only"]
    D --> G["Logistic regression and LightGBM, 5-fold CV"]
    E --> G
    F --> G
    C --> H["Segment drivers and one-point uplift"]
    C --> I["Rating cells and delay bands"]
    G --> J["300 DPI PNGs & Plotly dashboard"]
    H --> J
    I --> J

    style B fill:#FEF3C7,stroke:#B45309,color:#0F172A
    style F fill:#CCFBF1,stroke:#0F766E,color:#0F172A
    style I fill:#FEE2E2,stroke:#B91C1C,color:#0F172A
```

### No-Leakage Sequence

```mermaid
sequenceDiagram
    autonumber
    participant B as Booking and flight records
    participant Q as Questionnaire
    participant M as Model
    B->>M: Trip purpose, cabin, loyalty, age, distance, delays
    Note over M: the booking-only model never sees the questionnaire
    Q->>M: Service ratings (survey models only)
    M->>M: P(satisfied), out of fold
    Q-->>M: Overall satisfaction, used only for training and scoring
```

---

## Data Dictionary & Audit

| Group | Columns |
|---|---|
| Profile | `gender`, `customer_type` (loyal or not), `age` |
| Trip | `travel_type` (business or personal), `travel_class` (Business, Eco, Eco Plus), `flight_distance`, `departure_delay`, `arrival_delay` |
| Ratings (0 to 5, 0 = not applicable) | wifi, departure/arrival time, online booking, gate location, food and drink, online boarding, seat comfort, entertainment, on-board service, leg room, baggage, check-in, inflight service, cleanliness |
| Target | `satisfaction`: satisfied (43.3%) or neutral/dissatisfied |

| Check | Count | Action |
|---|---:|---|
| Impossible value or unknown label (sentinel 100,000,000, "MMMMM", "XXXXXXXX") | 6 rows | removed |
| Missing target, category, rating, age, distance or departure delay | 6 rows | removed |
| Missing arrival delay | 310 | filled with the departure delay |
| Rating 0 ("not applicable") | 15,930 answers | kept as missing |

The identifiers (`Numero`, `id`) are not used as features.

---

## Models & Hyperparameters

| Model | Specification |
|---|---|
| Logistic regression | Median imputation with missing-value flags, standardized features, L2 penalty C = 1 |
| LightGBM | 400 trees, learning rate 0.05, 63 leaves, min child 40, row and column subsampling 0.8, native missing values |

---

## Mathematical Formulation

### 1. Rating Effect per Segment

$$\log \frac{P(\text{satisfied})}{1 - P(\text{satisfied})} = \beta_0 + \sum_{k=1}^{14} \beta_k r_k + \gamma \log(1 + \text{delay})$$

$\beta_k$ is the change in log-odds for one more point on service $k$, other ratings held fixed.

### 2. One-Point Uplift

$$\Delta_k = \frac{1}{n} \sum_i \left[\hat p(x_i \text{ with } r_{ik} \to \min(r_{ik} + 1, 5)) - \hat p(x_i)\right]$$

### 3. Near-Deterministic Cell

A (segment, rating, level) cell is near-deterministic when its satisfied share is at most 1% or at least 99%.

---

## Results

Prediction (stratified 5-fold CV):

| Feature set | Logistic AUC | LightGBM AUC | LightGBM accuracy |
|---|---:|---:|---:|
| Survey ratings + profile | 0.966 | **0.996** | 96.5% |
| Survey ratings only | 0.926 | 0.991 | 95.0% |
| Booking and flight data only | 0.846 | 0.868 | 80.4% |

LightGBM gain (full set): online boarding 28.3%, wifi 19.3%, business trip 10.9%, Business class 7.9%, entertainment 5.1%.

Segments: 72.0% satisfied on business trips in Business class, 31.2% on business trips in Economy, 10.2% on personal trips.

Satisfied share by wifi rating:

| Wifi rating | Business trip, Business class | Business trip, Economy | Personal trip |
|---|---:|---:|---:|
| 0 (not applicable) | 100.0% | 98.5% | 100.0% |
| 1 | 67.1% | 0.1% | 0.0% |
| 2 | 58.1% | 5.8% | 0.0% |
| 3 | 59.4% | 7.0% | 0.0% |
| 4 | 79.8% | 58.7% | 25.9% |
| 5 | 99.0% | 98.8% | 100.0% |

None of the 25,181 personal travellers who rated wifi 1 to 3 is satisfied.

Simulated gain of one more point (points of satisfied share):

| Service | Business class | Business trip, Economy | Personal trip |
|---|---:|---:|---:|
| Wifi | +4.2 | **+14.8** | **+18.2** |
| Online boarding | **+5.3** | +6.5 | +0.0 |
| Baggage handling | +2.6 | +6.8 | +0.0 |
| Inflight service | +2.3 | +6.5 | +0.0 |
| Check-in | +3.0 | +5.8 | +0.1 |
| Seat comfort | +3.1 | +3.7 | +0.1 |

Arrival delay: 47.3% satisfied when on time, 41.3% at 1-15 minutes, 35.5% at 16-60 minutes, 35.6% at 61-180 minutes, 36.3% beyond 3 hours.

---

## Visual Evidence & Interactive Dashboard

- **Interactive Plotly Dashboard** (AUC by feature set, uplift heatmap, delays): [`artifacts/dashboard.html`](artifacts/dashboard.html)
- **Executed Notebook**: [`notebooks/apsat_passenger_satisfaction_study.ipynb`](notebooks/apsat_passenger_satisfaction_study.ipynb)

<div align="center">
  <img src="images/apsat_audit_predictability.png" alt="Audit and predictability" width="95%"/>
  <br/>
  <sub>Figure 1: The 91 pairwise rating correlations on the raw and cleaned file, and AUC by feature set and model.</sub>
</div>
<br/>
<div align="center">
  <img src="images/apsat_driver_priorities.png" alt="Driver priorities" width="95%"/>
  <br/>
  <sub>Figure 2: Simulated gain of one more rating point per service and segment, and gain against today's mean rating.</sub>
</div>
<br/>
<div align="center">
  <img src="images/apsat_wifi_rule_delays.png" alt="Wifi pattern and delays" width="95%"/>
  <br/>
  <sub>Figure 3: Satisfied share by wifi rating per segment, and by arrival delay.</sub>
</div>

---

## Quickstart & Reproduction

```powershell
# Install dependencies
C:\Users\elmas\AppData\Local\Programs\Python\Python310\python.exe -m pip install -r requirements.txt

# The workbook (Data sheet only) is included in data/raw/
.\run.ps1
C:\Users\elmas\AppData\Local\Programs\Python\Python310\python.exe -m pytest -v
```

A full run takes about 2 minutes (most of it reading the Excel file).

---

## Project Structure

```text
APSAT/
├── artifacts/
│   ├── dashboard.html                    # Plotly HTML dashboard
│   └── results.json                      # Full metrics export
├── data/
│   └── raw/
│       └── airline_passenger_satisfaction.xlsx
├── images/
│   ├── apsat_audit_predictability.png
│   ├── apsat_driver_priorities.png
│   └── apsat_wifi_rule_delays.png
├── notebooks/
│   └── apsat_passenger_satisfaction_study.ipynb
├── src/
│   ├── core/
│   │   ├── apsat_config.py               # Columns, ratings, feature sets, segments, limits
│   │   └── apsat_contracts.py            # Typed domain contracts
│   ├── ingestion/
│   │   └── survey_loader.py              # Workbook reader, anomaly audit, delay repair
│   ├── features/
│   │   └── survey_features.py            # Not-applicable ratings, flags, log delays, segments
│   ├── modeling/
│   │   ├── driver_analysis.py            # Segment effects and one-point uplift
│   │   └── satisfaction_models.py        # Logistic regression, LightGBM, 5-fold CV
│   ├── evaluation/
│   │   └── satisfaction_evaluation.py    # Correlation audit, AUC, delays, rating cells
│   └── visualization/
│       ├── apsat_plotly_dashboard.py
│       └── apsat_static_figures.py
├── tests/
│   ├── test_apsat_audit_and_models.py
│   └── test_elmas_compliance.py
├── ELMAS.md                              # ElmasCore development charter
├── main.py                               # Orchestrator
├── pytest.ini
├── requirements.txt
└── run.ps1                               # One-click runner
```

---

## Scientific Conclusion

1. **Clean before computing anything.** One planted row with 100,000,000 in every rating sets all 91 pairwise rating correlations to 1.00; the true values range from -0.04 to 0.69 (mean 0.20). A correlation matrix, a VIF table or a log transform run on the raw file describes that row, not the passengers.
2. **Predicting satisfaction from the same questionnaire is easy and of little use.** With the ratings, LightGBM reaches 0.996 AUC. Without them, using only what the airline knows from bookings and operations, it still reaches 0.868, mainly through the trip purpose and the cabin: 72% of business travellers in Business class are satisfied, 10% of personal travellers.
3. **The answers are too regular for a real survey.** Satisfaction follows the wifi rating almost mechanically, and 38% of passengers sit in a segment × wifi level where the satisfied share is at most 1% or at least 99%. This dataset is probably synthetic, or its label was derived from the ratings. The driver results below describe this dataset; they are not evidence of what real passengers value.
4. **Within that limit, priorities differ by segment.** Wifi dominates for business travellers in economy (+14.8 points for one more point) and for personal travellers (+18.2). In Business class, online boarding (+5.3) comes first, then wifi, seat comfort and check-in.
5. **Delays cost most in the first hour.** The satisfied share falls from 47.3% on time to 35.5% at 16-60 minutes and stays there for longer delays.

Limitations: the origin of the survey is not documented; the uplift is a model simulation on observational data, not the effect of a real service improvement; the train split only, without the Kaggle test split.

---

## Roadmap

- [x] Anomaly audit with counted removals and repairs
- [x] Survey vs booking feature sets
- [x] Segment drivers and one-point uplift
- [ ] Validation on the Kaggle test split
- [ ] Ordinal models for the 1-5 ratings
- [ ] Cross-check against documented real data (for example complaint rates in the US DOT Air Travel Consumer Report)

---

## FAQ

**Why not use the rating 0 as a low score?**  
The questionnaire uses 0 for "not applicable" (no wifi on board, no online booking). Passengers with 0 are in fact the most satisfied: 100% of personal travellers with wifi 0 are satisfied.

**Why keep a model without the ratings if it scores lower?**  
An airline does not have the ratings of a passenger who did not answer the survey. Only the booking and flight data are available for everyone, so that model is the one that can target service recovery.

**What makes the data look synthetic?**  
In real surveys, satisfaction varies within every rating level. Here, whole groups of tens of thousands of passengers are either all satisfied or all dissatisfied once the trip purpose and the wifi score are known.

---

## Author

<div align="center">

**ElmasCore** &bull; *From Data to Systems*

[![GitHub](https://img.shields.io/badge/GitHub-elm--as-181717?style=for-the-badge&logo=github)](https://github.com/elm-as)

</div>
