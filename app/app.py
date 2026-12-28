
from pathlib import Path

import streamlit as st
import tensorflow as tf
from tensorflow import keras
import numpy as np
import pandas as pd
import cv2


# ==========================================
# 1. CONFIGURATION
# ==========================================

ROOT = Path(__file__).resolve().parents[1]

MODEL_PATH = ROOT / "models" / "best_model.keras"

IMG_SIZE = 160

CLASSES = ["ACR2", "ACR3", "ACR4", "ACR5"]

st.set_page_config(
    page_title="BreastMRI-AI",
    page_icon="🧬",
    layout="wide"
)


# ==========================================
# 2. LOAD MODEL
# ==========================================

@st.cache_resource
def load_model():

    model = keras.models.load_model(
        MODEL_PATH,
        compile=False
    )

    if model.name != "CNN_Scratch":
        raise ValueError("Unexpected model")

    return model


# ==========================================
# 3. IMAGE PREPROCESSING
# ==========================================

def preprocess_image(image_bytes):

    original = tf.io.decode_jpeg(
        image_bytes,
        channels=3
    )

    image = tf.image.resize_with_pad(
        original,
        IMG_SIZE,
        IMG_SIZE
    )

    image = tf.cast(image, tf.uint8)

    return original.numpy(), image


# ==========================================
# 4. PREDICTION
# ==========================================

def predict_image(model, image):

    image_batch = tf.expand_dims(
        image,
        axis=0
    )

    probabilities = model(
        image_batch,
        training=False
    ).numpy()[0]

    class_index = int(
        np.argmax(probabilities)
    )

    return class_index, probabilities


# ==========================================
# 5. GRAD-CAM
# ==========================================

def generate_gradcam(model, image, class_index):

    conv_indices = [
        i for i, layer in enumerate(model.layers)
        if isinstance(layer, keras.layers.Conv2D)
    ]

    last_conv_index = conv_indices[-1]

    image_batch = tf.expand_dims(
        tf.cast(image, tf.float32),
        axis=0
    )

    x = image_batch

    for layer in model.layers[:last_conv_index + 1]:

        x = layer(x, training=False)

    conv_outputs = x

    with tf.GradientTape() as tape:

        tape.watch(conv_outputs)

        x = conv_outputs

        for layer in model.layers[last_conv_index + 1:]:

            x = layer(x, training=False)

        class_score = x[:, int(class_index)]

    grads = tape.gradient(
        class_score,
        conv_outputs
    )

    if grads is None:
        raise ValueError("Gradients not available")

    grads = tf.cast(grads, tf.float32)

    activations = tf.cast(
        conv_outputs[0],
        tf.float32
    )

    weights = tf.reduce_mean(
        grads,
        axis=(0, 1, 2)
    )

    heatmap = tf.reduce_sum(
        activations * weights,
        axis=-1
    )

    heatmap = tf.maximum(heatmap, 0)

    heatmap = tf.math.divide_no_nan(
        heatmap,
        tf.reduce_max(heatmap)
    )

    heatmap = tf.image.resize(
        heatmap[..., tf.newaxis],
        (IMG_SIZE, IMG_SIZE)
    )

    return tf.squeeze(heatmap).numpy()


# ==========================================
# 6. GRAD-CAM OVERLAY
# ==========================================

def create_overlay(image, heatmap):

    image = image.numpy().astype(np.uint8)

    heatmap_uint8 = np.uint8(
        255 * np.clip(heatmap, 0, 1)
    )

    colored_heatmap = cv2.applyColorMap(
        heatmap_uint8,
        cv2.COLORMAP_JET
    )

    colored_heatmap = cv2.cvtColor(
        colored_heatmap,
        cv2.COLOR_BGR2RGB
    )

    alpha = 0.4 * heatmap[..., np.newaxis]

    overlay = (
        (1 - alpha) * image
        + alpha * colored_heatmap
    )

    return colored_heatmap, overlay.astype(np.uint8)


# ==========================================
# 7. SIDEBAR
# ==========================================

with st.sidebar:

    st.title("🧬 BreastMRI-AI")

    st.markdown("### Informations du projet")

    st.write("Classification d'IRM mammaires")

    st.write("**Modèle :** CNN Scratch")

    st.write("**Framework :** TensorFlow / Keras")

    st.write("**Explicabilité :** Grad-CAM")

    st.divider()

    st.markdown("### Classes")

    for class_name in CLASSES:
        st.write(class_name)

    st.divider()

    st.markdown("### Performances sur le test")

    st.metric("Accuracy", "23.44 %")

    st.metric("F1 Macro", "11.78 %")

    st.caption(
        "Résultats expérimentaux sur les images "
        "du jeu de test."
    )

    st.divider()

    st.write("**Réalisé par :** Mariem JOUILI")

    st.write("École Polytechnique de Sousse")


# ==========================================
# 8. MAIN INTERFACE
# ==========================================

st.title("🧬 BreastMRI-AI")

st.subheader(
    "Classification d'IRM mammaires "
    "par Deep Learning"
)

st.warning(
    "Application académique expérimentale. "
    "Elle ne constitue pas un outil de diagnostic "
    "médical et ne remplace pas un radiologue."
)

try:

    model = load_model()

except Exception as error:

    st.error(f"Erreur de chargement : {error}")

    st.stop()


st.success("Modèle chargé avec succès")

uploaded_file = st.file_uploader(
    "Importer une image IRM mammaire",
    type=["jpg", "jpeg"]
)


# ==========================================
# 9. IMAGE ANALYSIS
# ==========================================

if uploaded_file is not None:

    try:

        original, image = preprocess_image(
            uploaded_file.getvalue()
        )

        col1, col2 = st.columns(2)

        with col1:

            st.subheader("Image originale")

            st.image(
                original,
                width=300
            )

        with col2:

            st.subheader("Image prétraitée")

            st.image(
                image.numpy(),
                width=300
            )

        if st.button(
            "Analyser l'image",
            type="primary",
            use_container_width=True
        ):

            with st.spinner("Analyse en cours..."):

                class_index, probabilities = predict_image(
                    model,
                    image
                )

                predicted_class = CLASSES[class_index]

                score = float(
                    probabilities[class_index]
                )

                st.divider()

                st.header("Résultats de classification")

                result_col1, result_col2 = st.columns(2)

                with result_col1:

                    st.metric(
                        "Classe prédite",
                        predicted_class
                    )

                with result_col2:

                    st.metric(
                        "Score du modèle",
                        f"{score * 100:.2f} %"
                    )

                st.subheader("Scores par classe")

                for name, probability in zip(
                    CLASSES,
                    probabilities
                ):

                    st.write(
                        f"{name} : "
                        f"{probability * 100:.2f} %"
                    )

                    st.progress(
                        float(
                            np.clip(probability, 0, 1)
                        )
                    )

                scores_df = pd.DataFrame({
                    "Classe": CLASSES,
                    "Score (%)": probabilities * 100
                })

                st.bar_chart(
                    scores_df.set_index("Classe")
                )

                st.caption(
                    "Ces scores ne sont pas des "
                    "probabilités cliniques calibrées."
                )

                # ==========================
                # 10. EXPLAINABILITY
                # ==========================

                st.divider()

                st.header("Explicabilité : Grad-CAM")

                heatmap = generate_gradcam(
                    model,
                    image,
                    class_index
                )

                colored_heatmap, overlay = create_overlay(
                    image,
                    heatmap
                )

                g1, g2, g3 = st.columns(3)

                with g1:

                    st.image(
                        image.numpy(),
                        caption="Image prétraitée",
                        use_container_width=True
                    )

                with g2:

                    st.image(
                        colored_heatmap,
                        caption="Carte Grad-CAM",
                        use_container_width=True
                    )

                with g3:

                    st.image(
                        overlay,
                        caption="Superposition Grad-CAM",
                        use_container_width=True
                    )

                st.info(
                    "Grad-CAM visualise les régions "
                    "ayant contribué à la prédiction. "
                    "Il ne confirme pas la présence "
                    "ni la localisation d'une lésion."
                )

                st.error(
                    "Les performances du modèle sont "
                    "insuffisantes pour une utilisation "
                    "clinique."
                )

    except Exception as error:

        st.error(f"Erreur pendant l'analyse : {error}")

else:

    st.info(
        "Importez une image JPG ou JPEG "
        "pour commencer l'analyse."
    )


# ==========================================
# 11. FOOTER
# ==========================================

st.divider()

st.caption(
    "BreastMRI-AI | Projet académique Data Science "
    "| Deep Learning & Explainable AI | 2026-2027"
)
