
from pathlib import Path

import streamlit as st
import tensorflow as tf
from tensorflow import keras
import numpy as np
import cv2


# ==========================================
# 1. CONFIGURATION
# ==========================================

ROOT = Path(__file__).resolve().parents[1]

MODEL_PATH = ROOT / "models" / "best_model.keras"

IMG_SIZE = 160

CLASSES = ["ACR2", "ACR3", "ACR4", "ACR5"]

st.set_page_config(
    page_title="IRM mammaire · BreastMRI-AI",
    page_icon=":material/radiology:",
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
# 7. INTERFACE
# ==========================================

def percentage(value):
    return f"{value * 100:.2f}".replace(".", ",") + " %"


with st.sidebar:
    st.header(":primary[:material/radiology:] BreastMRI-AI", anchor=False)
    st.caption("Imagerie médicale · Projet académique")
    st.divider()
    st.subheader("Modèle", anchor=False)
    st.markdown("**CNN Scratch**  \nTensorFlow / Keras")
    model_status = st.empty()
    st.caption("Classes prédites")
    st.markdown("  ".join(f":gray-badge[{name}]" for name in CLASSES))
    st.divider()
    st.subheader("Jeu de test", anchor=False)
    accuracy, f1 = st.columns(2)
    accuracy.metric("Exactitude", "23,44 %")
    f1.metric("F1 macro", "11,78 %")
    st.caption("Performances insuffisantes pour un usage clinique.")
    st.divider()
    st.markdown("**Mariem JOUILI**  \nÉcole Polytechnique de Sousse")
    st.caption("Data Science · 2026–2027")


st.badge("Recherche expérimentale", icon=":material/science:", color="primary")
st.title("Analyse d’IRM mammaire", anchor=False)
st.markdown(
    "Importez une coupe pour comparer les scores des quatre classes ACR "
    "et visualiser les régions qui influencent le modèle."
)
st.warning(
    "Cette application ne fournit aucun diagnostic et ne remplace pas un radiologue.",
    icon=":material/info:",
)

with st.card("Importer une image", icon=":material/cloud_upload:", height="content"):
    uploaded_file = st.file_uploader(
        "Sélectionner une IRM mammaire au format JPG ou JPEG",
        type=["jpg", "jpeg"],
        label_visibility="collapsed",
    )
    st.caption("JPG ou JPEG · Utilisez uniquement des images anonymisées.")

try:
    model = load_model()
except Exception as error:
    st.error(f"Impossible de charger le modèle. {error}")
    st.stop()

model_status.badge("Modèle chargé", icon=":material/check_circle:", color="primary")

if uploaded_file is None:
    st.subheader("Déroulement de l’analyse", anchor=False)
    steps = [
        ("Aperçu", "photo_library", "Comparez la coupe originale à l’image de 160 × 160 pixels utilisée par le modèle."),
        ("Classification", "bar_chart", "Consultez la classe prédite et le score attribué à chaque classe ACR."),
        ("Grad-CAM", "layers", "Examinez la carte de chaleur seule ou superposée à l’image prétraitée."),
    ]
    for column, (title, icon, detail) in zip(st.columns(3), steps):
        with column.card(title, icon=f":material/{icon}:"):
            st.markdown(detail)
    st.stop()

try:
    original, image = preprocess_image(uploaded_file.getvalue())
except (tf.errors.InvalidArgumentError, ValueError):
    st.error("Image illisible. Vérifiez le fichier ou sélectionnez une autre image JPEG.")
    st.stop()

left, right = st.columns(2)
with left.card("Image originale", caption=f"{original.shape[1]} × {original.shape[0]} px"):
    st.image(original, width=360, alt="Coupe IRM importée")
with right.card("Entrée du modèle", caption=f"{IMG_SIZE} × {IMG_SIZE} px"):
    st.image(image.numpy(), width=360, alt="Coupe redimensionnée avec marges")

if st.button("Analyser l’image", icon=":material/analytics:", type="primary", width="stretch"):
    try:
        with st.spinner("Calcul des scores…"):
            class_index, probabilities = predict_image(model, image)

        st.header("Résultats de classification", anchor=False)
        summary, scores = st.columns([2, 3])
        with summary.card("Prédiction", icon=":material/model_training:"):
            st.metric("Classe prédite", CLASSES[class_index])
            st.metric("Score du modèle", percentage(probabilities[class_index]))

        with scores.card("Scores par classe", icon=":material/bar_chart:"):
            for name, probability in zip(CLASSES, probabilities):
                st.progress(
                    float(np.clip(probability, 0, 1)),
                    text=f"**{name}** · {percentage(probability)}",
                )
        st.caption("Ces scores ne sont pas des probabilités cliniques calibrées.")
        st.error("Les performances du modèle sont insuffisantes pour une utilisation clinique.")

        st.header("Carte d’activation Grad-CAM", anchor=False)
        with st.spinner("Génération de la carte de chaleur…"):
            heatmap = generate_gradcam(model, image, class_index)
            colored_heatmap, overlay = create_overlay(image, heatmap)

        views = [
            ("Image prétraitée", image.numpy()),
            ("Carte de chaleur", colored_heatmap),
            ("Superposition", overlay),
        ]
        for column, (label, pixels) in zip(st.columns(3), views):
            with column.card(label):
                st.image(pixels, width="stretch", alt=f"{label} pour la coupe importée")
        st.info(
            "Grad-CAM met en évidence les régions qui ont contribué à la prédiction. "
            "La carte ne confirme ni la présence ni la localisation d’une lésion."
        )
    except Exception as error:
        st.error(f"Erreur pendant l’analyse. {error}")
