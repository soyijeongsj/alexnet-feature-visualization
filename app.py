# Loading packages and the model functions
import json
from pathlib import Path

import pandas as pd
import streamlit as st
from PIL import Image, ImageOps

from model import load_model, analyze_image, optimize_image
from model import layer_positions, channel_counts, crop_image, tensor_to_image, make_overlay


# Creating the page and layer/channel controls
st.set_page_config(page_title="AlexNet Feature Visualization", layout="wide")
st.title("AlexNet Feature Visualization")
st.write("Explore which patterns activate individual channels in pretrained AlexNet.")

results_folder = Path(st.sidebar.text_input("Results folder", "results"))
layer_name = st.sidebar.selectbox("Layer", list(layer_positions))
channel = int(st.sidebar.number_input("Channel", min_value=0, max_value=channel_counts[layer_name] - 1, value=0))
folder = results_folder / f"{layer_name}_{channel}"
st.caption("Scores are mean post-ReLU activations. Overlay colors are scaled separately for each image.")

settings_path = results_folder / "settings.json"
if settings_path.exists():
    with open(settings_path) as file:
        settings = json.load(file)
    st.sidebar.write("Saved channels:", settings["channels"][layer_name])
    if settings["status"] != "complete":
        st.warning("This experiment is still incomplete. Finished files are shown below.")


# Uploading an image and showing its activation map
st.subheader("1. Upload an image")
uploaded_file = st.file_uploader("Choose a JPG or PNG", type=["jpg", "jpeg", "png"])
if uploaded_file is not None:
    if "model" not in st.session_state:
        with st.spinner("Loading pretrained AlexNet..."):
            st.session_state.model = load_model()
    image = ImageOps.exif_transpose(Image.open(uploaded_file)).convert("RGB")
    activation_map, score = analyze_image(st.session_state.model, image, layer_name, channel)
    cropped_image = crop_image(image)
    left, right = st.columns(2)
    left.image(cropped_image, caption="The exact 224 x 224 input crop", width=300)
    right.image(make_overlay(cropped_image, activation_map), caption=f"Mean activation: {score:.4f}", width=300)


# Showing the three saved optimized images
st.subheader("2. Optimized patterns")
if (folder / "optimized_seed_0.png").exists():
    columns = st.columns(3)
    for seed in range(3):
        path = folder / f"optimized_seed_{seed}.png"
        if path.exists():
            columns[seed].image(str(path), caption=f"Seed {seed}", width=224)
    if (results_folder / "metrics.csv").exists():
        metrics = pd.read_csv(results_folder / "metrics.csv")
        selected_results = metrics[(metrics["layer"] == layer_name) & (metrics["channel"] == channel)]
        st.dataframe(selected_results, hide_index=True)
        if (selected_results["gain"] <= 0).any():
            st.warning("Some runs did not improve. An inactive ReLU can have zero gradient on the starting noise.")
    if (folder / "activation_curve.png").exists():
        st.image(str(folder / "activation_curve.png"), width=550)
else:
    st.info("Run python experiment.py to save results, or choose a saved channel.")

# Optional: create one more pattern for any channel in the interface.
if st.button("Generate a pattern for this channel"):
    if "model" not in st.session_state:
        st.session_state.model = load_model()
    with st.spinner("Optimizing image pixels..."):
        optimized_image, scores = optimize_image(st.session_state.model, layer_name, channel)
    st.image(tensor_to_image(optimized_image), width=224)
    st.write(f"Mean activation: {scores[0]:.4f} -> {scores[-1]:.4f}")


# Showing the five highest-activating natural images
st.subheader("3. Top five dataset images")
if (folder / "top_images.csv").exists():
    top_images = pd.read_csv(folder / "top_images.csv")
    show_overlay = st.checkbox("Show activation overlays", value=True)
    columns = st.columns(5)
    for index, row in top_images.iterrows():
        rank = int(row["rank"])
        filename = f"overlay_{rank}.png" if show_overlay else f"top_{rank}.png"
        columns[index].image(str(folder / filename), use_container_width=True,
                             caption=f"{row['class_name']}: {row['score']:.3f}")

st.caption("Compare edges, colors, and textures. A channel's preferred patterns do not prove that it has one semantic meaning.")
if (results_folder / "evaluation.png").exists():
    st.subheader("4. Evaluation")
    st.image(str(results_folder / "evaluation.png"), use_container_width=True)