"""
app.py - FedLungScope: Privacy-Preserving Federated ML for Chest X-Ray Triage & Disease Assessment
Run:  streamlit run app.py --server.port 8501 --server.address 0.0.0.0 --server.enableCORS false
"""
import json
import subprocess
import sys
from pathlib import Path

import cv2
import joblib
import matplotlib
import numpy as np
import pandas as pd
import streamlit as st

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
from features import (CLASSES, analyse_opacity, extract_hog, hog_edge_map, load_image_any,  # noqa: E402
                      make_overlay, preprocess, validate_xray)

# Streamlit >=1.50 replaced use_container_width with width="stretch"
WIDE = ({"width": "stretch"} if tuple(int(x) for x in st.__version__.split(".")[:2]) >= (1, 50)
        else {"use_container_width": True})
st.set_page_config(page_title="FedLungScope", page_icon="🫁", layout="wide")
CONF_THRESHOLD = 0.65
COLORS = {"Normal": "#16a34a", "Pneumonia": "#ea580c", "Tuberculosis": "#dc2626", "Uncertain": "#ca8a04"}
# Opacity ratio that counts as "extensive" for each condition (used for severity grading)
RATIO_SCALE = {"Normal": 0.15, "Pneumonia": 0.25, "Tuberculosis": 0.12}


# ------------------------------------------------------------------ first-run training (for cloud deploys)
def ensure_model():
    """If no trained model exists (fresh deploy), generate demo data and train the federated model."""
    if (ROOT / "models" / "global_model.pkl").exists():
        return
    with st.spinner("First run: generating demo data and training the federated model (about 15 s)..."):
        (ROOT / "models").mkdir(exist_ok=True)
        (ROOT / "metrics").mkdir(exist_ok=True)
        for script in ("src/generate_demo_data.py", "src/federated_train.py"):
            subprocess.run([sys.executable, script], cwd=ROOT, check=True)


ensure_model()


# ------------------------------------------------------------------ cached loaders
@st.cache_resource
def load_model():
    p = ROOT / "models" / "global_model.pkl"
    return joblib.load(p)["model"] if p.exists() else None


@st.cache_data
def load_json(name):
    p = ROOT / name
    return json.loads(p.read_text()) if p.exists() else None


def sample_files():
    d = ROOT / "data" / "test"
    return sorted(p for p in d.rglob("*") if p.suffix.lower() in {".png", ".jpg", ".jpeg"}) if d.exists() else []


# ------------------------------------------------------------------ clinical logic
def grade_state(pred, p_normal, ratio):
    """Mild / Moderate / Severe from model probability + lung opacity ratio."""
    score = 0.5 * (1 - p_normal) + 0.5 * min(ratio / RATIO_SCALE[pred], 1.0)
    if pred == "Normal" and ratio < 0.08 and p_normal >= 0.5:
        return "None", score
    return ("Mild" if score < 0.40 else "Moderate" if score < 0.65 else "Severe"), score


def build_findings(pred, a):
    """Plain-language description of WHAT the X-ray shows and WHERE (zones, pattern, spread)."""
    zones = a["zones"]
    involved = {k: v for k, v in zones.items() if v >= 0.10}
    out = []
    if not involved:
        out.append("Both lung fields look largely clear; no significant zone of increased opacity.")
        if pred != "Normal":
            out.append(f"The model leans towards **{pred}**, but opacity is minimal, so the pattern is subtle or early.")
        return out
    sides = {k.split()[0] for k in involved}
    spread = "Bilateral (both lungs)" if len(sides) == 2 else f"Unilateral ({next(iter(sides))} lung)"
    top = max(involved, key=involved.get)
    out.append(f"**Distribution:** {spread}. Most affected zone: **{top.lower()}** ({involved[top]*100:.0f}% opaque).")
    out.append("**Involved zones:** " + ", ".join(f"{k.lower()} ({v*100:.0f}%)" for k, v in
                                                   sorted(involved.items(), key=lambda kv: -kv[1])))
    if a["largest_frac"] >= 0.08:
        out.append("**Pattern:** large confluent white area, a consolidation-like pattern.")
    elif a["n_regions"] >= 4:
        out.append(f"**Pattern:** multiple smaller nodular / patchy opacities (about {a['n_regions']} separate foci).")
    else:
        out.append("**Pattern:** scattered or diffuse patchy opacity.")
    up = np.mean([zones["Right upper"], zones["Left upper"]])
    low = np.mean([zones["Right lower"], zones["Left lower"]])
    if pred == "Tuberculosis":
        out.append("Upper-zone predominance fits typical post-primary TB." if up >= low else
                   "Lower-zone predominance is atypical for TB; confirm with sputum tests.")
    elif pred == "Pneumonia":
        out.append("Mid/lower-zone involvement fits typical pneumonia." if low >= up else
                   "Upper-zone predominance is atypical for pneumonia; consider TB work-up.")
    return out


# ------------------------------------------------------------------ header
st.title("🫁 FedLungScope")
st.caption("Privacy-Preserving Federated ML for Chest X-Ray Triage & Disease Assessment. Classic ML (HOG + SGD log-loss) trained with Federated Averaging across 3 hospitals. "
           "Clinical decision support, not a diagnosis.")

model, kb, results = load_model(), load_json("disease_kb.json"), load_json("metrics/results.json")
if model is None or kb is None:
    st.error("Model not found. In the terminal run:  `python src/generate_demo_data.py` then "
             "`python src/federated_train.py`, then refresh this page.")
    st.stop()
if results and results.get("data_source", "").startswith("synthetic"):
    st.info("Running on **synthetic demo X-rays** (generated for the demo). Add real data for real-world performance.")

tab1, tab2, tab3 = st.tabs(["🩻 Live X-Ray Screening", "📊 Model Verification", "🔒 Privacy & Architecture"])

# ================================================================== TAB 1
with tab1:
    src = st.radio("X-ray source", ["Upload an X-ray", "Use a built-in sample"], horizontal=True)
    rgb, truth = None, None
    if src == "Upload an X-ray":
        up = st.file_uploader("Chest X-ray image", type=["png", "jpg", "jpeg", "bmp", "tif", "tiff"])
        rgb = load_image_any(up) if up else None
    else:
        files = sample_files()
        if files:
            pick = st.selectbox("Sample test X-ray", files, format_func=lambda p: f"{p.parent.name} / {p.name}")
            rgb, truth = load_image_any(pick), pick.parent.name.title()
        else:
            st.warning("No samples found in data/test. Run the data generator.")

    if rgb is None:
        st.info("Upload a chest X-ray or choose a sample to begin.")
    else:
        ok, msg = validate_xray(rgb)
        if not ok:
            st.error(f"❌ Input rejected: {msg}")
        else:
            gray = preprocess(rgb)
            proba = model.predict_proba(extract_hog(gray).reshape(1, -1))[0]
            pred = CLASSES[int(np.argmax(proba))]
            conf = float(proba.max())
            an = analyse_opacity(gray)
            state, score = grade_state(pred, float(proba[0]), an["ratio"])
            uncertain = conf < CONF_THRESHOLD

            c1, c2, c3 = st.columns(3)
            c1.image(cv2.resize(gray, (384, 384), interpolation=cv2.INTER_CUBIC), caption="Original (grayscale, normalised)",
                     **WIDE)
            hog_rgb = cv2.cvtColor(cv2.applyColorMap(cv2.resize(hog_edge_map(gray), (384, 384)), cv2.COLORMAP_INFERNO),
                                   cv2.COLOR_BGR2RGB)
            c2.image(hog_rgb, caption="HOG gradient edge map", **WIDE)
            c3.image(make_overlay(gray, an["mask"]), caption="Lung opacity overlay (red = dense / white areas)",
                     **WIDE)

            # ---- Clinical Assessment Card
            col = COLORS["Uncertain"] if uncertain else COLORS[pred]
            title = "Uncertain: Manual Doctor Review Required" if uncertain else pred
            st.markdown(
                f"""<div style="border-left:8px solid {col};padding:14px 18px;border-radius:8px;
                background:{col}18;margin:12px 0">
                <div style="font-size:0.85rem;opacity:.75">PREDICTED CONDITION</div>
                <div style="font-size:1.7rem;font-weight:700;color:{col}">{title}</div>
                <div>Model's top guess: <b>{pred}</b> at <b>{conf*100:.1f}%</b> confidence</div></div>""",
                unsafe_allow_html=True)
            if uncertain:
                st.warning(f"Confidence is below {CONF_THRESHOLD*100:.0f}%. Treat the result below as a hint only "
                           "and have a qualified doctor review this image.")
            if truth:
                st.caption(f"Demo sample ground-truth folder label: **{truth}**")

            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Confidence", f"{conf*100:.1f}%")
            m2.metric("Radiographic state", state if state != "None" else "No abnormal pattern")
            m3.metric("Lung opacity ratio", f"{an['ratio']*100:.1f}%")
            m4.metric("Severity score", f"{score:.2f}")
            st.bar_chart(pd.DataFrame({"Probability": proba}, index=CLASSES), height=180)

            info = kb[pred]
            st.subheader("What the X-ray shows")
            for line in build_findings(pred, an):
                st.markdown(f"- {line}")
            st.markdown(f"- **Estimated state: {state}.** {info['severity_notes'].get(state, '')}")
            st.caption("Typical region for this condition: " + info["affected_region"])
            with st.expander("Opacity by lung zone"):
                zdf = pd.DataFrame({"Zone": list(an["zones"]), "Opacity %": [round(v * 100, 1) for v in an["zones"].values()]})
                st.dataframe(zdf, hide_index=True, **WIDE)

            st.subheader(f"About {pred}")
            st.write(info["overview"])
            a, b = st.columns(2)
            with a:
                st.markdown("**Common symptoms**")
                st.markdown("\n".join(f"- {s}" for s in info["symptoms"]))
                st.markdown("**Typical X-ray signs**")
                st.markdown("\n".join(f"- {s}" for s in info["typical_xray_signs"]))
            with b:
                st.markdown("**Suggested next steps**")
                st.markdown("\n".join(f"- {s}" for s in info["follow_up_tests"]))
                st.markdown(f"**Urgency:** {info['urgency']}")
            st.error("⚠️ **Clinical decision-support disclaimer:** This tool is an educational screening aid and "
                     "is **not** a medical diagnosis. It was not clinically validated. Only a qualified "
                     "radiologist or physician can diagnose. Seek medical care for any symptoms.")

# ================================================================== TAB 2
with tab2:
    if not results:
        st.warning("Run `python src/federated_train.py` to produce metrics/results.json.")
    else:
        f = results["final"]
        st.caption(f"Global model after {results['config']['rounds']} FedAvg rounds, evaluated on "
                   f"{results['config']['n_test']} held-out test X-rays ({results['data_source']}).")
        k = st.columns(4)
        k[0].metric("Accuracy", f"{f['accuracy']*100:.1f}%")
        k[1].metric("Recall (Sensitivity)", f"{f['recall']*100:.1f}%")
        k[2].metric("Precision", f"{f['precision']*100:.1f}%")
        k[3].metric("F1-Score", f"{f['f1']*100:.1f}%")
        st.caption("Precision, recall and F1 are macro-averaged over Normal / Pneumonia / Tuberculosis.")

        left, right = st.columns(2)
        with left:
            st.subheader("Confusion matrix")
            cm = np.array(results["confusion_matrix"])
            fig, ax = plt.subplots(figsize=(4.6, 4))
            ax.imshow(cm, cmap="Blues")
            ax.set_xticks(range(3), results["labels"], rotation=20)
            ax.set_yticks(range(3), results["labels"])
            ax.set_xlabel("Predicted")
            ax.set_ylabel("Actual")
            for i in range(3):
                for j in range(3):
                    ax.text(j, i, cm[i, j], ha="center", va="center",
                            color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=13)
            fig.tight_layout()
            st.pyplot(fig)
        with right:
            st.subheader("Learning curve across federated rounds")
            rdf = pd.DataFrame(results["rounds"]).set_index("round")
            st.line_chart(rdf[["accuracy", "f1"]], height=320)
            st.caption(f"Accuracy: round 1 = {rdf.accuracy.iloc[0]*100:.1f}% → round {len(rdf)} = "
                       f"{rdf.accuracy.iloc[-1]*100:.1f}%. The global model improves as hospitals' knowledge is averaged.")

        st.subheader("Per-class performance")
        pdf = pd.DataFrame(results["per_class"]).set_index("class")
        st.dataframe(pdf.style.format({"precision": "{:.2f}", "recall": "{:.2f}", "f1": "{:.2f}"}),
                     **WIDE)
        st.subheader("Federated model vs. a single hospital training alone")
        cmp = pd.DataFrame({"Test accuracy": {**{h["name"] + " (alone)": h["local_only_accuracy"] for h in results["hospitals"]},
                                              "Federated global model": f["accuracy"]}})
        st.bar_chart(cmp, height=260)

# ================================================================== TAB 3
with tab3:
    st.subheader("How the system protects patient privacy")
    st.graphviz_chart("""
    digraph G { rankdir=LR; bgcolor="transparent";
      node [shape=box, style="rounded,filled", fillcolor="#e0f2fe", fontname="Helvetica"];
      H1 [label="Hospital 1\\nprivate X-rays\\n(stay here)"]; H2 [label="Hospital 2\\nprivate X-rays\\n(stay here)"];
      H3 [label="Hospital 3\\nprivate X-rays\\n(stay here)"];
      S [label="Central Server\\nFedAvg", fillcolor="#dcfce7"];
      H1 -> S [label="coef_, intercept_"]; H2 -> S [label="coef_, intercept_"]; H3 -> S [label="coef_, intercept_"];
      S -> H1 [style=dashed, label="global"]; S -> H2 [style=dashed]; S -> H3 [style=dashed]; }""")
    if not results:
        st.warning("Train the model to unlock the interactive audit.")
    else:
        pv = results["privacy"]
        a, b, c = st.columns(3)
        a.metric("Raw images shared", pv["raw_images_shared"])
        b.metric("Payload / hospital / round", f"{pv['payload_bytes_per_hospital_per_round']/1024:.1f} KB")
        c.metric("Weight tensor", f"coef_ {pv['coef_shape'][0]}×{pv['coef_shape'][1]}")

        st.markdown("#### 🔍 Inspect what a hospital actually transmits")
        h = st.selectbox("Hospital", [x["name"] for x in results["hospitals"]], key="hosp")
        rnd = st.slider("Federated round", 1, results["config"]["rounds"], 1)
        msg = next(w for w in pv["wire_log"] if w["client"] == h and w["round"] == rnd)
        info = next(x for x in results["hospitals"] if x["name"] == h)
        l, r = st.columns(2)
        with l:
            st.markdown(f"**🏥 Stays inside {h}** (never transmitted)")
            st.markdown(f"- {info['n_train']} X-ray images\n- Class mix (Normal/Pneu/TB): {info['class_counts']}\n"
                        "- Patient identity and pixel data")
        with r:
            st.markdown("**📡 Sent to the central server**")
            st.json({"client": msg["client"], "round": msg["round"], "images_sent": msg["images_sent"],
                     "num_examples": msg["num_examples"], "coef_shape": msg["coef_shape"],
                     "coef_preview_first_6": msg["coef_preview"], "intercept_": msg["intercept"],
                     "payload_bytes": msg["payload_bytes"]})
        st.markdown("#### ✅ Data isolation audit")
        st.caption("SHA-256 fingerprints of every image file were compared across hospitals. Zero shared files.")
        st.dataframe(pd.DataFrame([{"Pair": k, "Identical images shared": v, "Status": "✅ Isolated" if v == 0 else "⚠️ Overlap"}
                                   for k, v in pv["dataset_overlap_between_hospitals"].items()]),
                     hide_index=True, **WIDE)
        with st.expander("Federated Averaging, step by step"):
            st.markdown("""
1. The server sends the current global `coef_` / `intercept_` to every hospital.
2. Each hospital trains an `SGDClassifier(loss="log_loss")` on its **own** HOG features.
3. Each hospital uploads only its updated weights and its sample count.
4. The server computes `w_global = Σ (n_k / N) · w_k` (FedAvg).
5. Repeat for 8 rounds. The global model improves without anyone seeing another hospital's images.

**Limits:** weight updates can still leak some information in theory. Production systems add secure aggregation
and differential privacy (not included here).""")
