from pathlib import Path

import joblib
import numpy as np
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"

QUESTIONS = [
    "Saya merasa sulit untuk menenangkan diri",
    "Saya sadar dengan mulut saya yang terasa kering",
    "Saya tidak bisa merasakan perasaan positif sama sekali",
    "Saya mengalami kesulitan bernapas (misalnya, sering terengah-engah atau tidak dapat bernapas tanpa usaha fisik)",
    "Saya merasa sulit untuk berinisiatif untuk melakukan sesuatu",
    "Saya cenderung bereaksi berlebihan terhadap situasi",
    "Saya merasakan gemetar (misalnya, pada tangan)",
    "Saya merasa sangat gelisah",
    "Saya khawatir akan situasi di mana saya mungkin panik dan membuat diri saya terlihat bodoh",
    "Saya merasa tidak punya apa-apa untuk dinantikan",
    "Saya merasa diri saya mudah tersinggung",
    "Saya merasa sulit untuk santai",
    "Saya merasa sedih dan tertekan",
    "Saya tidak toleran terhadap apa pun yang menghalangi saya untuk menyelesaikan tugas",
    "Saya merasa hampir panik",
    "Saya tidak mampu merasakan antusiasme terhadap apa pun",
    "Saya merasa tidak berharga",
    "Saya merasa mudah tersinggung",
    "Saya sadar dengan tindakan jantung saya meskipun saya tidak melakukan aktivitas fisik",
    "Saya merasa takut tanpa alasan yang jelas",
    "Saya merasa hidup tidak berarti",
]

OPTION_LABELS = {
    0: "0 = Tidak pernah",
    1: "1 = Kadang-kadang",
    2: "2 = Sering",
    3: "3 = Selalu",
}

CLASS_ORDER = ["Normal", "Ringan", "Sedang", "Berat", "Sangat Berat"]

MODEL_FILES = {
    "Depression": MODELS_DIR / "Depression.joblib",
    "Anxiety": MODELS_DIR / "Anxiety.joblib",
    "Stress": MODELS_DIR / "Stress.joblib",
}

TARGET_ID = {
    "Depression": "Depresi",
    "Anxiety": "Kecemasan",
    "Stress": "Stres",
}


@st.cache_resource
def load_models():
    loaded = {}
    errors = {}
    for name, path in MODEL_FILES.items():
        try:
            if not path.exists():
                errors[name] = f"File tidak ditemukan: {path.name}"
                continue
            loaded[name] = joblib.load(path)
        except Exception as exc:
            errors[name] = str(exc)
    return loaded, errors


def decode_label(pred):
    try:
        idx = int(pred)
    except Exception:
        return str(pred)
    if 0 <= idx < len(CLASS_ORDER):
        return CLASS_ORDER[idx]
    return str(pred)


def main():
    st.set_page_config(
        page_title="Prediksi Kesehatan Mental DASS-21",
        page_icon="🧠",
        layout="centered",
    )

    st.title("Prediksi Kesehatan Mental Mahasiswa")
    st.caption(
        "Model SVM + SMOTE + Optuna berbasis DASS-21 (mahasiswa Universitas Bumigora). "
        "Hasil ini bersifat skrining awal dan tidak menggantikan asesmen klinis profesional."
    )

    models, load_errors = load_models()
    if load_errors:
        st.warning("Beberapa model gagal dimuat:")
        for k, v in load_errors.items():
            st.write(f"- **{k}**: {v}")

    if not models:
        st.error("Tidak ada model yang berhasil dimuat. Periksa folder `models/`.")
        st.stop()

    st.subheader("Kuesioner DASS-21")
    st.write(
        "Pilih angka yang paling sesuai dengan kondisi yang Anda rasakan selama **satu minggu terakhir**."
    )

    answers = []
    with st.form("dass21_form"):
        for i, question in enumerate(QUESTIONS, start=1):
            val = st.radio(
                f"**ITEM{i}.** {question}",
                options=[0, 1, 2, 3],
                format_func=lambda x: OPTION_LABELS[x],
                horizontal=True,
                key=f"item_{i}",
            )
            answers.append(val)
        submitted = st.form_submit_button("Prediksi", use_container_width=True)

    if not submitted:
        st.info("Isi 21 item di atas, lalu tekan **Prediksi**.")
        return

    x = np.array(answers, dtype=float).reshape(1, -1)
    st.subheader("Hasil Prediksi")

    cols = st.columns(3)
    for col, (target, model) in zip(cols, models.items()):
        with col:
            st.markdown(f"### {TARGET_ID.get(target, target)}")
            try:
                pred = model.predict(x)[0]
                label = decode_label(pred)
                st.metric("Tingkat", label)

                if hasattr(model, "predict_proba"):
                    proba = model.predict_proba(x)[0]
                    classes = getattr(model, "classes_", list(range(len(proba))))
                    rows = []
                    for c, p in zip(classes, proba):
                        rows.append(
                            {
                                "Kelas": decode_label(c),
                                "Probabilitas": f"{float(p) * 100:.1f}%",
                            }
                        )
                    st.dataframe(rows, hide_index=True, use_container_width=True)
            except Exception as exc:
                st.error(f"Gagal prediksi: {exc}")

    with st.expander("Ringkasan jawaban Anda"):
        st.write({f"ITEM{i}": a for i, a in enumerate(answers, start=1)})

    st.caption(
        "Catatan: label model mereplikasi kategori DASS-21 dari pola 21 item. "
        "Gunakan hasil ini hanya sebagai skrining awal."
    )


if __name__ == "__main__":
    main()
