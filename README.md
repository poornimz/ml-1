# End-to-End Machine Learning Project with MLflow (Wine Quality Prediction)

An end-to-end Machine Learning web application that predicts red wine quality from 11 physicochemical features using an ElasticNet regression pipeline, tracked with **MLflow** and served via a **Flask** frontend deployed on **Render** (with optional Docker + AWS EC2/ECR CI/CD support).

---

## Project Architecture & Workflow

1. **Data Ingestion** — Downloads and extracts the wine quality dataset into `artifacts/data_ingestion/`.
2. **Data Validation** — Validates dataset columns and data types against `schema.yaml`.
3. **Data Transformation** — Splits the dataset into `train.csv` and `test.csv` (75/25 split).
4. **Model Trainer** — Trains an `ElasticNet` model (`params.yaml`) and saves `artifacts/model_trainer/model.joblib`.
5. **Model Evaluation** — Computes `RMSE`, `MAE`, and `R2` metrics, saves `metrics.json`, and logs runs/artifacts with **MLflow**.
6. **Web Application (Frontend + Backend)** — Flask app (`app.py`) serving HTML/CSS/Bootstrap templates (`templates/index.html`, `templates/results.html`) for real-time predictions.

---

## Project Structure

```text
├── .github/workflows/main.yaml      # GitHub Actions CI/CD pipeline (AWS)
├── artifacts/                       # Generated pipeline outputs & trained model
├── config/config.yaml               # Pipeline paths & data source config
├── research/                        # Jupyter notebooks for stage prototyping
├── src/mlProject/
│   ├── components/                  # Data ingestion, validation, transformation, training, evaluation
│   ├── config/                      # ConfigurationManager
│   ├── constants/                   # Config, params, and schema file paths
│   ├── entity/                      # Frozen dataclasses for stage configs
│   ├── pipeline/                    # Training stage pipelines & PredictionPipeline
│   └── utils/                       # Common utilities (YAML, JSON, directories)
├── static/                          # CSS, JS, and image assets for the frontend
├── templates/                       # Flask HTML templates (index.html, results.html)
├── app.py                           # Flask web application
├── main.py                          # Executes all 5 training & evaluation stages
├── params.yaml                      # Model hyperparameters (alpha, l1_ratio)
├── schema.yaml                      # Dataset schema definition
├── requirements.txt                 # Python dependencies
├── setup.py                         # Local package setup (mlProject)
└── Dockerfile                       # Container configuration
