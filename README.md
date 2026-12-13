# Expected Goals (xG) on the Cloud

Coursework 2 for **COS7054-B Cloud AI** (University of Bradford), UB 26025833.

This project builds an **expected goals (xG) model**: the probability that a football shot becomes a goal. The model is trained on StatsBomb open data, packaged as a production-ready scikit-learn pipeline, and placed in a proposed serverless architecture on AWS.

## Results

| Model | ROC AUC (test) | Log loss | Total xG (244 goals) |
|---|---|---|---|
| **Logistic regression** | **0.787** | **0.2537** | **240.5** |
| Random Forest | 0.782 | 0.2575 | 240.0 |
| Gradient Boosting | 0.767 | 0.2616 | 234.6 |
| StatsBomb xG (reference) | 0.794 | 0.2505 | 243.5 |

The logistic regression is not significantly different from the commercial StatsBomb xG (95% bootstrap interval of the ROC AUC difference: [-0.025, +0.015]).

## Data

- **Source:** [StatsBomb Open Data](https://github.com/statsbomb/open-data), accessed with `statsbombpy`.
- **Scope:** 16 editions of 6 international tournaments (men's and women's World Cups and Euros, Copa America 2024, African Cup of Nations 2023), 511 matches, 12,832 shots after cleaning.
- The data are **not included** in this repository: the notebook downloads them directly from the StatsBomb repository.

Data provided by StatsBomb.

## Repository structure

```
├── xG.ipynb                  # full notebook: data, cleaning, EDA, pipeline, evaluation
├── xg_features.py            # feature engineering (distance, angle, freeze frame features)
├── predict_xg.py             # production prediction function
├── models/
│   ├── xg_pipeline.joblib            # trained pipeline (logistic regression)
│   └── xg_pipeline_metadata.json     # training date, data, metrics, scikit-learn version
└── figures/                  # figures used in the report
```

## How to run

The notebook runs on **Google Colab**. Open `xG.ipynb` and select *Runtime > Run all*. The required libraries are installed in the first cells:

```bash
pip install statsbombpy mplsoccer scikit-learn
```

**Google Drive access:** the notebook mounts Google Drive (`drive.mount`) to save its intermediate files, so Colab will ask you to authorise access to **your own** Drive. All files are written to `/content/drive/MyDrive/CW2_xG/` (shots, cleaned data, features, figures, `xg_features.py`, `predict_xg.py` and the saved model), and the folders are created automatically. On the first run, the shots are downloaded from StatsBomb, which takes several minutes; the following runs reuse the saved files.

## Using the saved model

```python
from predict_xg import load_pipeline, predict_xg

load_pipeline("models/xg_pipeline.joblib")

shot = {
    "location": [108, 40],
    "shot_type": "Open Play",
    "shot_body_part": "Right Foot",
    "shot_technique": "Normal",
    "play_pattern": "Regular Play",
    "shot_freeze_frame": [
        {"location": [119, 40], "teammate": False, "position": {"name": "Goalkeeper"}}
    ],
}

predict_xg(shot)  # [0.217]
```

The function accepts one shot, a list of shots or a DataFrame in the raw StatsBomb format. Penalties receive a fixed xG of 0.71. The pipeline must be loaded with the same scikit-learn version as the one stored in the metadata file.

## AI use

An AI model, Claude (Anthropic), was used during this project. See the declaration of AI use in the appendix of the report.
