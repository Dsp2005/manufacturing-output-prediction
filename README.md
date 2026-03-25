# Manufacturing Equipment Output Prediction

This project predicts `Parts_Per_Hour` for manufacturing equipment using a trained linear regression model.

## Project Folders

- `frontend/` - web page files
- `backend/` - FastAPI app, model code, dataset, saved model, and tests

## How To Run

### 1. Open The Project In VS Code

Open this folder:

`C:\Users\dheeraj\Documents\New project 2`

### 2. Activate The Virtual Environment

Open a terminal in VS Code and run:

```powershell
& "C:\Users\dheeraj\Documents\New project 2\.venv\Scripts\Activate.ps1"
```

### 3. Move To The Backend Folder

```powershell
cd "C:\Users\dheeraj\Documents\New project 2\backend"
```

### 4. Start The App

Run these commands:

```powershell
$env:PYTHONPATH='src'
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

If port `8000` is busy, use:

```powershell
$env:PYTHONPATH='src'
python -m uvicorn app.main:app --host 127.0.0.1 --port 8001
```

### 5. Open In Browser

If you used port `8000`, open:

[http://127.0.0.1:8000](http://127.0.0.1:8000)

If you used port `8001`, open:

[http://127.0.0.1:8001](http://127.0.0.1:8001)

API docs are available at:

- [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)
- [http://127.0.0.1:8001/docs](http://127.0.0.1:8001/docs)

## How To Stop

Press `Ctrl + C` in the terminal.

## Dataset

The dataset is already saved here:

`backend\data\manufacturing_dataset_1000_samples.csv`

## Trained Model

The trained model is already saved here:

`backend\models\linear_regression_pipeline.joblib`

You do not need to train again unless you want to create a new model.

## Retrain The Model

If you want to train again, run this from the `backend` folder:

```powershell
$env:PYTHONPATH='src'
python -m manufacturing_output_prediction.train --data-path "data\manufacturing_dataset_1000_samples.csv"
```

## Run Tests

From the `backend` folder:

```powershell
$env:PYTHONPATH='src'
python -m pytest tests
```
