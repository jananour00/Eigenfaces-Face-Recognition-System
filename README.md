# Eigenfaces Face Recognition System

PCA (from scratch, SVD) + KNN (Euclidean / Cosine) face recognition on the ORL dataset with
open-set unknown-face rejection and a Streamlit app.

```bash
pip install -r requirements.txt
python scripts/tune.py        # grid search on validation set -> results/best_config.json
python scripts/evaluate.py    # ROC/EER, confusion matrix, error analysis, preprocessing comparison
pytest -q                     # tests
streamlit run app.py          # web app
```

## Protocol
- 40 people -> 32 **known** (gallery) + 8 **unknown** (4 for threshold calibration, 4 for final test).
- Known people: 6 train / 2 validation / 2 test images each.
- Hyper-parameters and the unknown-rejection threshold use **validation only**; the test set is touched once at the end.

## Layout
`src/models` PCA, KNN, recognizer · `src/preprocessing` · `src/detection` Haar detector ·
`src/evaluation` metrics & experiment helpers · `src/backend/service.py` app backend · `app.py` Streamlit UI.
