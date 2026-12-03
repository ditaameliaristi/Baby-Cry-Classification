"""
Deteksi Penyebab Tangisan Bayi (Streamlit)
Konversi dari notebook bayi_nangis.ipynb

Alur:
  - Fitur  : MFCC (mean + std, 40 koefisien) -> vektor 80 dimensi
  - Model  : SVM (RBF) dan Random Forest
  - Model disimpan di model.joblib. Jika file ini ada, aplikasi langsung dipakai
    untuk prediksi. Jika belum ada, latih dari dataset (folder / zip) lewat sidebar.
"""

import tempfile
import warnings
import zipfile
from pathlib import Path

import joblib
import librosa
import librosa.display
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import SVC

warnings.filterwarnings("ignore")

# ----------------------------------------------------------------------------
# Konfigurasi
# ----------------------------------------------------------------------------
RANDOM_STATE = 42
MODEL_PATH = Path("model.joblib")
DEFAULT_DATASET_DIR = "data_audio"
AUDIO_EXTENSIONS = {".wav", ".mp3", ".flac", ".ogg", ".m4a"}

# Parameter MFCC (sama dengan notebook)
TARGET_SR = 22050
N_MFCC = 40
N_FFT = 2048
HOP_LENGTH = 512
MAX_DURATION = None  # contoh: 5.0 untuk membatasi audio 5 detik; None = seluruh durasi

TAG_MAP = {
    "hu": "Hungry",
    "bu": "Needs to burp",
    "bp": "Belly pain",
    "dc": "Discomfort",
    "ti": "Tired",
    "lo": "Lonely",
    "ch": "Cold/hot",
    "sc": "Scared",
}
KELAS_ID = {
    "Hungry": "Lapar",
    "Needs to burp": "Perlu sendawa",
    "Belly pain": "Sakit perut",
    "Discomfort": "Tidak nyaman",
    "Tired": "Lelah",
    "Lonely": "Kesepian",
    "Cold/hot": "Dingin/panas",
    "Scared": "Takut",
}


def nama_id(tag: str) -> str:
    """Kode tag (mis. 'hu') -> nama kelas Bahasa Indonesia (mis. 'Lapar')."""
    return KELAS_ID[TAG_MAP[tag]]


# ----------------------------------------------------------------------------
# Ekstraksi fitur
# ----------------------------------------------------------------------------
def extract_mfcc(file_path) -> np.ndarray:
    """Ekstrak statistik MFCC (mean dan std) menjadi vektor fitur berdimensi tetap."""
    y_signal, _ = librosa.load(str(file_path), sr=TARGET_SR, mono=True)

    if y_signal.size == 0:
        raise ValueError("Audio kosong")

    if MAX_DURATION is not None:
        y_signal = y_signal[: int(TARGET_SR * MAX_DURATION)]

    # Hindari sinyal terlalu pendek untuk STFT
    if len(y_signal) < N_FFT:
        y_signal = np.pad(y_signal, (0, N_FFT - len(y_signal)))

    mfcc = librosa.feature.mfcc(
        y=y_signal, sr=TARGET_SR, n_mfcc=N_MFCC, n_fft=N_FFT, hop_length=HOP_LENGTH
    )
    features = np.concatenate([np.mean(mfcc, axis=1), np.std(mfcc, axis=1)])
    return features.astype(np.float32)


# ----------------------------------------------------------------------------
# Dataset
# ----------------------------------------------------------------------------
def scan_dataset(root: Path) -> pd.DataFrame:
    """Cari folder kelas berpola <tag>_aug (di level mana pun) lalu kumpulkan file audionya."""
    records = []
    for class_dir in sorted(p for p in root.rglob("*") if p.is_dir()):
        name = class_dir.name.lower()
        if not name.endswith("_aug"):
            continue
        tag = name[:-4]
        if tag not in TAG_MAP:
            continue
        for audio_path in class_dir.rglob("*"):
            if audio_path.is_file() and audio_path.suffix.lower() in AUDIO_EXTENSIONS:
                records.append(
                    {
                        "file_path": str(audio_path.resolve()),
                        "tag": tag,
                        "label": TAG_MAP[tag],
                        "filename": audio_path.name,
                    }
                )
    return pd.DataFrame(records)


def extract_zip(uploaded_zip) -> Path:
    """Ekstrak zip yang diunggah ke folder sementara dan kembalikan path-nya."""
    tmp_dir = Path(tempfile.mkdtemp(prefix="data_audio_"))
    with zipfile.ZipFile(uploaded_zip) as zf:
        zf.extractall(tmp_dir)
    return tmp_dir


# ----------------------------------------------------------------------------
# Training
# ----------------------------------------------------------------------------
def evaluate(y_true, y_pred) -> dict:
    return {
        "Accuracy": accuracy_score(y_true, y_pred),
        "Precision_macro": precision_score(y_true, y_pred, average="macro", zero_division=0),
        "Recall_macro": recall_score(y_true, y_pred, average="macro", zero_division=0),
        "F1_macro": f1_score(y_true, y_pred, average="macro", zero_division=0),
    }


def train_models(df: pd.DataFrame, progress=None) -> dict:
    """Ekstrak fitur, latih SVM + Random Forest, dan kembalikan bundle model + evaluasi."""
    feature_rows, valid_idx, errors = [], [], []
    total = len(df)
    for n, (idx, row) in enumerate(df.iterrows(), start=1):
        try:
            feature_rows.append(extract_mfcc(row["file_path"]))
            valid_idx.append(idx)
        except Exception as e:  # noqa: BLE001
            errors.append({"file_path": row["file_path"], "error": str(e)})
        if progress is not None:
            progress.progress(n / total, text=f"Ekstraksi MFCC {n}/{total}")

    if not feature_rows:
        raise ValueError("Tidak ada audio yang berhasil diekstrak.")

    df_valid = df.loc[valid_idx].reset_index(drop=True)
    X = np.vstack(feature_rows)
    le = LabelEncoder()
    y = le.fit_transform(df_valid["tag"].to_numpy())

    if pd.Series(y).value_counts().min() < 2:
        raise ValueError("Ada kelas dengan kurang dari 2 file; stratified split tidak bisa dilakukan.")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=RANDOM_STATE, stratify=y
    )

    if progress is not None:
        progress.progress(1.0, text="Melatih SVM...")
    svm = Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "classifier",
                SVC(
                    kernel="rbf",
                    C=10,
                    gamma="scale",
                    probability=True,
                    class_weight="balanced",
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )
    svm.fit(X_train, y_train)

    if progress is not None:
        progress.progress(1.0, text="Melatih Random Forest...")
    rf = RandomForestClassifier(
        n_estimators=300,
        random_state=RANDOM_STATE,
        class_weight="balanced",
        n_jobs=-1,
        max_features="sqrt",
    )
    rf.fit(X_train, y_train)

    preds = {"SVM": svm.predict(X_test), "Random Forest": rf.predict(X_test)}
    labels_idx = np.arange(len(le.classes_))
    target_names = [f"{t} - {nama_id(t)}" for t in le.classes_]

    metrics = pd.DataFrame({name: evaluate(y_test, p) for name, p in preds.items()}).T
    metrics.index.name = "Model"
    reports = {
        name: classification_report(
            y_test, p, labels=labels_idx, target_names=target_names, zero_division=0, output_dict=True
        )
        for name, p in preds.items()
    }
    cms = {name: confusion_matrix(y_test, p, labels=labels_idx) for name, p in preds.items()}

    return {
        "svm": svm,
        "rf": rf,
        "label_encoder": le,
        "metrics": metrics,
        "reports": reports,
        "confusion_matrices": cms,
        "class_counts": df_valid["tag"].value_counts().sort_index(),
        "n_train": len(y_train),
        "n_test": len(y_test),
        "n_errors": len(errors),
    }


@st.cache_resource(show_spinner=False)
def load_bundle(path: str, mtime: float):
    """mtime dipakai sebagai kunci cache supaya model baru otomatis terbaca."""
    return joblib.load(path)


# ----------------------------------------------------------------------------
# Prediksi
# ----------------------------------------------------------------------------
def predict_audio(file_path, bundle: dict, model_key: str) -> dict:
    model = bundle["svm"] if model_key == "SVM" else bundle["rf"]
    le = bundle["label_encoder"]

    feat = extract_mfcc(file_path).reshape(1, -1)
    proba = model.predict_proba(feat)[0]
    nama_kelas = [nama_id(t) for t in le.classes_]
    tabel = pd.Series(proba, index=nama_kelas).sort_values(ascending=False)
    pred_tag = le.classes_[proba.argmax()]
    return {
        "tag": pred_tag,
        "label": nama_id(pred_tag),
        "confidence": float(proba.max()),
        "tabel": tabel,
    }


def plot_audio(file_path):
    y, sr = librosa.load(str(file_path), sr=TARGET_SR, mono=True)
    fig, axes = plt.subplots(1, 2, figsize=(12, 3))
    librosa.display.waveshow(y, sr=sr, ax=axes[0])
    axes[0].set_title("Waveform")
    axes[0].set_xlabel("Waktu (detik)")
    S = librosa.amplitude_to_db(np.abs(librosa.stft(y)), ref=np.max)
    img = librosa.display.specshow(S, sr=sr, x_axis="time", y_axis="hz", ax=axes[1])
    axes[1].set_title("Spektrogram")
    fig.colorbar(img, ax=axes[1], format="%+2.0f dB")
    fig.tight_layout()
    return fig, len(y) / sr


def save_to_temp(uploaded) -> str:
    suffix = Path(getattr(uploaded, "name", "rekaman.wav")).suffix or ".wav"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(uploaded.getvalue())
        return tmp.name


# ----------------------------------------------------------------------------
# UI
# ----------------------------------------------------------------------------
st.set_page_config(page_title="Deteksi Tangisan Bayi", page_icon="👶", layout="wide")
st.title("👶 Deteksi Penyebab Tangisan Bayi")
st.caption("Klasifikasi tangisan bayi berbasis MFCC dengan SVM dan Random Forest.")

# --- Sidebar: model & pelatihan ---------------------------------------------
with st.sidebar:
    st.header("Pengaturan")
    model_key = st.radio("Model prediksi", ["SVM", "Random Forest"], index=0)

    st.divider()
    st.subheader("Latih model")
    st.caption(
        "Dataset berisi folder kelas berpola `hu_aug`, `bu_aug`, `bp_aug`, `dc_aug`, "
        "`ti_aug`, `lo_aug`, `ch_aug`, `sc_aug`."
    )
    zip_file = st.file_uploader("Unggah dataset (.zip)", type=["zip"])
    dataset_dir = st.text_input("...atau path folder dataset", value=DEFAULT_DATASET_DIR)
    train_clicked = st.button("🚀 Latih & simpan model")

if train_clicked:
    try:
        root = extract_zip(zip_file) if zip_file is not None else Path(dataset_dir)
        if not root.exists():
            raise FileNotFoundError(f"Folder dataset tidak ditemukan: {root.resolve()}")
        with st.spinner("Memindai dataset..."):
            df_data = scan_dataset(root)
        if df_data.empty:
            raise ValueError("Tidak ada file audio pada folder berpola *_aug.")
        st.info(f"Ditemukan {len(df_data)} file audio dari {df_data['tag'].nunique()} kelas.")
        bar = st.progress(0.0, text="Memulai...")
        new_bundle = train_models(df_data, progress=bar)
        joblib.dump(new_bundle, MODEL_PATH)
        bar.empty()
        st.success(f"Model dilatih dan disimpan ke {MODEL_PATH}.")
    except Exception as e:  # noqa: BLE001
        st.error(f"Gagal melatih model: {e}")

# --- Muat model ---------------------------------------------------------------
if not MODEL_PATH.exists():
    st.warning(
        "Belum ada model (`model.joblib`). Unggah dataset `.zip` atau isi path folder "
        "di sidebar, lalu klik **Latih & simpan model**. Setelah itu commit `model.joblib` "
        "ke repo agar aplikasi langsung bisa dipakai tanpa melatih ulang."
    )
    st.stop()

bundle = load_bundle(str(MODEL_PATH), MODEL_PATH.stat().st_mtime)

tab_pred, tab_eval, tab_data = st.tabs(["🎙️ Prediksi", "📊 Evaluasi model", "🗂️ Dataset"])

# --- Tab prediksi --------------------------------------------------------------
with tab_pred:
    st.subheader("Prediksi dari audio")
    uploaded = st.file_uploader(
        "Unggah rekaman tangisan bayi",
        type=[e.lstrip(".") for e in sorted(AUDIO_EXTENSIONS)],
    )
    if hasattr(st, "audio_input"):
        recorded = st.audio_input("...atau rekam langsung dari mikrofon")
    else:
        recorded = None

    source = uploaded or recorded
    if source is not None:
        st.audio(source)
        tmp_path = save_to_temp(source)
        try:
            with st.spinner("Menganalisis audio..."):
                hasil = predict_audio(tmp_path, bundle, model_key)
                fig, durasi = plot_audio(tmp_path)

            c1, c2 = st.columns([1, 2])
            with c1:
                st.metric("Prediksi", hasil["label"])
                st.metric("Keyakinan", f"{hasil['confidence'] * 100:.1f}%")
                st.caption(f"Model: {model_key} | Durasi: {durasi:.1f} detik")
            with c2:
                st.markdown("**Peluang tiap kelas**")
                st.bar_chart(hasil["tabel"])

            st.pyplot(fig)
            plt.close(fig)

            with st.expander("Tabel peluang"):
                st.dataframe(hasil["tabel"].round(3).to_frame("peluang"))
        except Exception as e:  # noqa: BLE001
            st.error(f"Gagal memproses audio: {e}")
        finally:
            Path(tmp_path).unlink(missing_ok=True)
    else:
        st.info("Unggah atau rekam audio untuk mulai.")

    st.caption("Hasil ini hanya estimasi dari model dan bukan diagnosis medis.")

# --- Tab evaluasi --------------------------------------------------------------
with tab_eval:
    st.subheader("Perbandingan model")
    st.caption(
        f"Split 80/20 terstratifikasi: {bundle['n_train']} data latih, {bundle['n_test']} data uji."
    )
    metrics = bundle["metrics"]
    st.dataframe(metrics.round(4))
    st.bar_chart(metrics)

    st.subheader("Classification report")
    pilih = st.selectbox("Model", list(bundle["reports"].keys()), key="eval_model")
    rep = pd.DataFrame(bundle["reports"][pilih]).T.round(3)
    st.dataframe(rep)

    st.subheader("Confusion matrix")
    cm = bundle["confusion_matrices"][pilih]
    labels = list(bundle["label_encoder"].classes_)
    fig_cm, ax_cm = plt.subplots(figsize=(7, 5.5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=labels, yticklabels=labels, ax=ax_cm)
    ax_cm.set_title(f"Confusion Matrix - {pilih}")
    ax_cm.set_xlabel("Prediksi")
    ax_cm.set_ylabel("Label sebenarnya")
    fig_cm.tight_layout()
    st.pyplot(fig_cm)
    plt.close(fig_cm)

# --- Tab dataset ---------------------------------------------------------------
with tab_data:
    st.subheader("Distribusi data latih")
    counts = bundle["class_counts"].rename(index=nama_id).rename("jumlah_file")
    st.bar_chart(counts)
    st.dataframe(counts.to_frame())
    if bundle.get("n_errors"):
        st.caption(f"{bundle['n_errors']} file gagal dibaca saat pelatihan.")

    st.subheader("Kode kelas")
    st.table(
        pd.DataFrame(
            [{"Kode": k, "English": v, "Indonesia": KELAS_ID[v]} for k, v in TAG_MAP.items()]
        )
    )
