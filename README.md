# 🫁 FedLungScope

### Privacy-Preserving Federated Machine Learning for Chest X-Ray Triage & Disease Assessment

<p align="center">
  <a href="https://fedlungscope-2rvejkhvnxeqzdqprsms4p.streamlit.app/#fed-lung-scope">
    <img src="https://img.shields.io/badge/🚀_LIVE_DEMO-Open_FedLungScope-brightgreen?style=for-the-badge" alt="Live Demo">
  </a>
</p>

Upload a chest X-ray and get a **condition (Normal / Pneumonia / Tuberculosis)**, a **confidence score**, an estimated **severity (Mild / Moderate / Severe)**, a plain-language description of **where and how the lungs are affected**, and suggested follow-up tests.

The model is trained using **Federated Averaging across 3 hospitals**, so raw patient images never leave their hospital.

> ⚠️ **Disclaimer:** Educational clinical decision-support prototype. Not a medical device and not clinically validated.

## ✨ Highlights

- **Classic ML:** HOG features (`scikit-image`) + `SGDClassifier(loss="log_loss")`. No PyTorch/TensorFlow. Runs on CPU in about 15 seconds.
- **Federated Learning:** Custom NumPy FedAvg loop, 3 hospital clients + 1 server, 8 rounds.
- **Explainable Output:** HOG edge map, lung-opacity overlay, per-zone opacity (upper/mid/lower × left/right), and pattern description.
- **Safety:** Rejects colour photos and blank files; flags confidence below 65% as uncertain and requires manual doctor review.
- **Privacy Audit:** Shows the hospital payload (`coef_`, `intercept_`) and SHA-256 proof that hospital datasets share no images.
- **Benchmarking:** Compares the federated model against each hospital training alone.

## 🏗️ Architecture

```text
Hospital 1 (private images) ─┐
Hospital 2 (private images) ─┼──► Central Server
Hospital 3 (private images) ─┘       │
                                     ▼
                              FedAvg Aggregation
                              Σ (nk/N) · wk
                                     │
                                     ▼
                              Global Model
                                8 Rounds
```

### Pipeline

Image → Validate grayscale → Resize 128×128 → Contrast stretch → HOG (1764-d) → SGD log-loss → Probabilities → Severity assessment → Report from `disease_kb.json`.

## 📂 Project Structure

```text
FedLungScope/
│
├── app.py
├── requirements.txt
├── disease_kb.json
│
├── src/
│   ├── generate_demo_data.py
│   ├── features.py
│   └── federated_train.py
│
├── data/
│   ├── hospital_1/
│   ├── hospital_2/
│   ├── hospital_3/
│   └── test/
│
├── models/
│   └── global_model.pkl
│
├── metrics/
│   └── results.json
│
└── .streamlit/
    └── config.toml
```

## ⚙️ Setup and Installation

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Generate synthetic demo data

```bash
python src/generate_demo_data.py
```

### 3. Train the federated model

```bash
python src/federated_train.py
```

### 4. Run the Streamlit application

```bash
streamlit run app.py --server.port 8501 --server.address 0.0.0.0 --server.enableCORS false --server.enableXsrfProtection false
```

`.streamlit/config.toml` already contains these server settings.

## 🩻 Using Real Kaggle X-rays

Dataset folders must be named:

- `NORMAL`
- `PNEUMONIA`
- `TUBERCULOSIS`

Run:

```bash
python src/generate_demo_data.py --split-real /path/to/kaggle_folder
python src/federated_train.py
```

This splits the dataset across 3 hospital clients and a 20% test set.

Alternatively, place images manually in `data/hospital_X/<CLASS>/` and `data/test/<CLASS>/`.

Pneumonia/Normal Kaggle datasets can be combined with a TB dataset such as Shenzhen or Montgomery.

## 📊 Results (Synthetic Demo Data)

Across 8 federated rounds, accuracy rises from approximately **46% in Round 1 to 90% in Round 8**.

Exact results are available in `metrics/results.json` and Tab 2 of the application.

> Synthetic X-rays are easier than real-world images. Actual performance on real clinical datasets may be lower.

## 🎯 Interview Talking Points

1. **Why Federated Learning?** Hospitals cannot freely pool patient images because of privacy requirements. FedAvg moves model updates instead of raw images.
2. **Why Classic ML?** HOG + linear SGD is computationally inexpensive, fast, and inspectable.
3. **FedAvg Mathematics:** `w = Σ (n_k/N) w_k`, weighting hospitals according to dataset size.
4. **Why Log Loss?** It produces probability estimates used for confidence scoring and the 65% uncertainty threshold.
5. **Severity Logic:** Combines model probability with measurable lung-opacity ratio.
6. **Limitations:** Synthetic data in the demo, HOG is weaker than CNNs, severity is heuristic, and model updates can still leak information.
7. **Future Improvements:** Secure aggregation, differential privacy (DP-SGD), FedProx, CNN backbone, Grad-CAM, and clinical validation.

## 🔮 Future Scope

- Secure aggregation
- Differential privacy
- FedProx for non-IID data
- CNN-based feature extraction
- Grad-CAM visual explanations
- Clinical validation

---

<p align="center">
  <b>FedLungScope – Privacy-Preserving Federated Learning for Healthcare 🫁</b>
</p>
