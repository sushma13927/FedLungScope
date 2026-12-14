# 🫁 FedLungScope : http://fedlungscope-2rvejkhvnxeqzdqprsms4p.streamlit.app/#fed-lung-scope
### Privacy-Preserving Federated Machine Learning for Chest X-Ray Triage & Disease Assessment
Upload a chest X-ray and get a **condition (Normal / Pneumonia / Tuberculosis)**, a **confidence score**, an
estimated **severity (Mild / Moderate / Severe)**, a plain-language description of **where and how the lungs are affected**
and suggested follow-up tests. The model is trained with **Federated Averaging across 3 hospitals**,
so raw patient images never leave their hospital.

> ⚠️ Educational clinical decision-support prototype. Not a medical device, not clinically validated.

## Highlights
- **Classic ML only:** HOG features (`scikit-image`) + `SGDClassifier(loss="log_loss")`. No PyTorch/TensorFlow. Runs on CPU in about 15 s.
- **Federated learning from scratch:** custom NumPy FedAvg loop, 3 hospital clients + 1 server, 8 rounds, no multiprocessing issues.
- **Explainable output:** HOG edge map, lung-opacity overlay, per-zone opacity (upper/mid/lower x left/right), pattern description.
- **Safety:** rejects colour photos / blank files; flags confidence < 65% as *Uncertain, manual doctor review required*.
- **Privacy audit in the UI:** shows the exact payload a hospital sends (`coef_`, `intercept_`) and SHA-256 proof that hospital datasets share no images.
- **Honest benchmarking:** federated model vs. each hospital training alone.

## Architecture
```
Hospital 1 (private images) ─┐  coef_, intercept_, n   ┌──────────────────────┐
Hospital 2 (private images) ─┼────────────────────────►│ Central server       │
Hospital 3 (private images) ─┘◄────────────────────────│ FedAvg: Σ (nk/N)·wk  │
                               global weights (8 rounds)└──────────────────────┘
```
Pipeline: image → validate grayscale → resize 128×128 → contrast stretch → HOG (1764-d) → SGD log-loss →
probabilities → severity = 0.5·(1−P(normal)) + 0.5·opacity-ratio score → report from `disease_kb.json`.

## Project structure
```
requirements.txt        disease_kb.json        app.py (3-tab Streamlit UI)
src/generate_demo_data.py   src/features.py    src/federated_train.py
data/hospital_1|2|3|test/{NORMAL,PNEUMONIA,TUBERCULOSIS}/   models/global_model.pkl   metrics/results.json
```

## Setup (CodeSandbox or local)
```bash
pip install -r requirements.txt && python src/generate_demo_data.py     # 1. data (synthetic demo)
python src/federated_train.py                                           # 2. federated training
streamlit run app.py --server.port 8501 --server.address 0.0.0.0 --server.enableCORS false --server.enableXsrfProtection false   # 3. app
```
(`.streamlit/config.toml` already holds these server settings.)

### Using real Kaggle X-rays
Folders must be named `NORMAL`, `PNEUMONIA`, `TUBERCULOSIS` (case-insensitive).
```bash
python src/generate_demo_data.py --split-real /path/to/kaggle_folder   # splits into 3 hospitals + 20% test
python src/federated_train.py
```
Or place images manually in `data/hospital_X/<CLASS>/` and `data/test/<CLASS>/`.
Pneumonia/Normal Kaggle sets plus a TB set (e.g. Shenzhen/Montgomery) can be combined into the three class folders.

## Results (synthetic demo data)
8 rounds: accuracy rises from ~46% (round 1) to ~90% (round 8). Exact numbers are in `metrics/results.json` and Tab 2.
Synthetic X-rays are easier than real ones, so expect lower scores on real data.

## Interview talking points
1. **Why federated?** Hospitals can't pool images because of privacy law (HIPAA/GDPR/DPDP). FedAvg moves the model to the data.
2. **Why classic ML?** HOG + linear SGD is cheap, fast and inspectable. A linear model also makes FedAvg exact: averaging `coef_` is a meaningful operation.
3. **FedAvg maths:** `w = Σ (n_k/N) w_k`, weighting hospitals by dataset size. Hospitals have different class mixes and scanner noise (non-IID), the main challenge in FL.
4. **Why `log_loss`?** It gives calibrated-ish probabilities, which drive the confidence and the <65% uncertainty rule.
5. **Severity logic:** combines model probability with a measurable image feature (lung opacity ratio), so it isn't a black box.
6. **Honest limitations:** synthetic data in the demo, HOG is weaker than CNNs, severity is heuristic, weight updates can still leak information.
7. **Next steps:** secure aggregation, differential privacy (DP-SGD), FedProx for non-IID data, a CNN backbone, Grad-CAM, and clinical validation.
