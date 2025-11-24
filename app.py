import streamlit as st
import tensorflow as tf
from PIL import Image, ImageOps
import numpy as np
import os

IMG_SIZE = (224, 224)

# Set page configuration
st.set_page_config(
    page_title="OncoVision: Cancer Detection",
    page_icon="images/icon.png", # You can add an icon if you have one
    layout="centered"
)

# --- CSS for styling ---
st.markdown("""
    <style>
    .main {
        background-color: #f5f5f5;
    }
    .title-text {
        color: #2c3e50;
        text-align: center;
        font-weight: bold;
    }
    .stButton>button {
        background-color: #e74c3c;
        color: white;
        width: 100%;
    }
    </style>
    """, unsafe_allow_html=True) 

# --- Model Loading with Caching ---
@st.cache_resource
def load_prediction_model(model_path):
    if not os.path.exists(model_path):
        return None
    try:
        # Native loading for .keras files is much more stable
        model = tf.keras.models.load_model(model_path)
        return model
    except Exception as e:
        st.error(f"Error loading model: {e}")
        return None
    
# --- Image Preprocessing ---
def import_and_predict(image_data, model):
    """
    Resizes and normalizes the image to match the training input.
    ADJUST 'size' below to match your training input (e.g., (224, 224) or (150, 150)).
    """
    # 1. Resize the image
    # NOTE: Change (224, 224) to the target size used during your training!
    size = (224, 224) 
    image = ImageOps.fit(image_data, size, Image.Resampling.LANCZOS)
    
    # 2. Convert to array
    img = np.asarray(image)
    
    # 3. Handle grayscale vs RGB
    if img.ndim == 2:  # If grayscale, convert to RGB (3 channels)
        img = np.stack((img,)*3, axis=-1)
    elif img.shape[2] == 4:  # If RGBA, convert to RGB
        img = img[:, :, :3]
        
    # 4. Normalize the image
    # NOTE: If you didn't rescale by 1./255 during training, remove the division.
    img = (img.astype(np.float32) / 255.0)
    
    # 5. Expand dimensions to match batch shape (1, height, width, channels)
    img_reshape = img[np.newaxis, ...]
    
    prediction = model.predict(img_reshape)
    
    return prediction

# --- Main Interface ---

st.markdown("<h1 class='title-text'>OncoVision AI Diagnosis</h1>", unsafe_allow_html=True)
st.markdown("---")

# 1. Selector for Cancer Type
analysis_type = st.radio(
    "Select the type of analysis you want to perform:",
    ("Lung Cancer Detection", "Leukemia Detection")
)

# Dynamic configuration based on selection
if analysis_type == "Lung Cancer Detection":
    model_file = 'model1.h5'
    # Define your specific classes for Lung Cancer here
    class_names = ["adenocarcinoma ", "benign", "squamous_cell_carcinoma"] # Update this list!
    
elif analysis_type == "Leukemia Detection":
    model_file = 'model2.keras'
    # Define your specific classes for Leukemia here
    class_names = ["Benign", "Early", "Pre", "Pro"] # Update this list!

# 2. Load the selected model
model = load_prediction_model(model_file)

if model is None:
    st.warning(f"⚠️ Model file `{model_file}` not found. Please place the .h5 file in the same directory as this script.")
else:
    st.success(f"✅ {analysis_type} System Active")

    # 3. File Uploader
    file = st.file_uploader("Upload a medical scan (JPG or PNG)", type=["jpg", "png", "jpeg"])

    if file is None:
        st.info("Please upload an image to proceed.")
    else:
        # Display the uploaded image
        image = Image.open(file)
        st.image(image, use_container_width=True, caption="Uploaded Scan")
        
        # Predict Button
        if st.button("Analyze Image"):
            with st.spinner(f"Analyzing for {analysis_type}..."):
                
                try:
                    if analysis_type == "Leukemia Detection":
                        img_height, img_width = 300, 300
                        
                    elif analysis_type == "Lung Cancer Detection":
                        img_height, img_width = 224, 224

                    img = tf.keras.utils.load_img(
                        file,
                        target_size=(img_height, img_width)
                    )

                    img_array = tf.keras.utils.img_to_array(img)
                    img_array = tf.expand_dims(img_array, 0)

                    predictions = model.predict(img_array)
                    score = predictions[0]

                    pred_class_index = np.argmax(score)
                    pred_class_name = class_names[pred_class_index]
                    pred_confidence = 100 * np.max(score)

                    st.markdown(f"### Prediction: **{pred_class_name}**")
                    st.markdown(f"### Confidence: **{pred_confidence:.2f}%**")
                    

                except Exception as e:
                    st.error(f"Error during prediction: {e}")
                    st.info("Hint: Check if your input image size matches the model's expected input shape in the code.")

# Sidebar Information
st.sidebar.title("About")
st.sidebar.info(
    "This application uses Deep Learning to assist in the early detection of "
    "Lung Cancer and Leukemia using medical imaging."
)
st.sidebar.warning("DISCLAIMER: This tool is for educational/research purposes only and is not a substitute for professional medical advice.")