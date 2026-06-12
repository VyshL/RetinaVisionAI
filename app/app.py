import google.generativeai as genai
from dotenv import load_dotenv
import os
import cv2
import numpy as np
import streamlit as st

from io import BytesIO
from datetime import datetime

from tensorflow.keras.models import load_model

from reportlab.lib.pagesizes import letter
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer
)
from reportlab.lib.styles import getSampleStyleSheet

load_dotenv()

genai.configure(
    api_key=os.getenv("GEMINI_API_KEY")
)
 
# ==================================================
# PAGE CONFIG
# ==================================================

st.set_page_config(
    page_title="RetinaVisionAI",
    page_icon="👁️",
    layout="centered"
)


# ==================================================
# PDF GENERATOR
# ==================================================

def generate_pdf(
    prediction,
    confidence,
    recommendation,
    description,
    gemini_analysis
):

    buffer = BytesIO()

    doc = SimpleDocTemplate(
        buffer,
        pagesize=letter
    )

    styles = getSampleStyleSheet()

    content = []

    content.append(
        Paragraph(
            "RetinaVisionAI Medical Screening Report",
            styles["Title"]
        )
    )

    content.append(Spacer(1, 12))

    content.append(
        Paragraph(
            f"<b>Date:</b> {datetime.now().strftime('%d-%m-%Y %H:%M:%S')}",
            styles["Normal"]
        )
    )

    content.append(Spacer(1, 10))

    content.append(
        Paragraph(
            f"<b>Prediction:</b> {prediction}",
            styles["Normal"]
        )
    )

    content.append(
        Paragraph(
            f"<b>Confidence:</b> {confidence:.2f}%",
            styles["Normal"]
        )
    )

    content.append(
        Paragraph(
            f"<b>Description:</b> {description}",
            styles["Normal"]
        )
    )

    content.append(
        Paragraph(
            f"<b>Recommendation:</b> {recommendation}",
            styles["Normal"]
        )
    )

    content.append(Spacer(1, 20))
    content.append(
         Paragraph(
            "<b>AI Analysis</b>",
            styles["Heading2"]
         )
    )

    content.append(
        Paragraph(
            gemini_analysis,
            styles["Normal"]
        )
    )

    content.append(Spacer(1, 12))

    content.append(
        Paragraph(
            "Generated using AI-assisted diabetic retinopathy screening.",
            styles["Italic"]
        )
    )
     

    doc.build(content)

    pdf = buffer.getvalue()

    buffer.close()

    return pdf


# ==================================================
# LOAD MODEL
# ==================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH = os.path.join(
    BASE_DIR,
    "..",
    "models",
    "retina_model_v2.h5"
)

try:
    model = load_model(MODEL_PATH)
except Exception as e:
    st.error(f"Error loading model: {e}")
    st.stop()


# ==================================================
# CLASS LABELS
# ==================================================

class_names = {
    0: "No DR",
    1: "Mild",
    2: "Moderate",
    3: "Severe",
    4: "Proliferative DR"
}

class_info = {
    0: "No signs of diabetic retinopathy detected.",
    1: "Mild diabetic retinopathy detected. Regular monitoring is recommended.",
    2: "Moderate diabetic retinopathy detected. Medical consultation is advised.",
    3: "Severe diabetic retinopathy detected. Immediate ophthalmologist evaluation is recommended.",
    4: "Proliferative diabetic retinopathy detected. Urgent specialist attention is recommended."
}

recommendations = {
    0: "Maintain healthy blood sugar levels and attend routine eye checkups.",
    1: "Schedule periodic eye examinations and monitor diabetes carefully.",
    2: "Consult an ophthalmologist for further evaluation and treatment.",
    3: "Seek medical attention as soon as possible.",
    4: "Urgent specialist consultation is strongly recommended."
}


# ==================================================
# IMAGE PREPROCESSING
# ==================================================

def preprocess_image(uploaded_file):

    file_bytes = np.asarray(
        bytearray(uploaded_file.read()),
        dtype=np.uint8
    )

    img = cv2.imdecode(
        file_bytes,
        cv2.IMREAD_COLOR
    )

    img = cv2.cvtColor(
        img,
        cv2.COLOR_BGR2RGB
    )

    img = cv2.resize(
        img,
        (224, 224)
    )

    img = img / 255.0

    img = np.expand_dims(
        img,
        axis=0
    )

    return img

def get_gemini_analysis(prediction, confidence):

    try:

        model = genai.GenerativeModel(
            "models/gemini-2.5-flash"
        )

        prompt = f"""
        You are an eye specialist.

        Predicted condition: {prediction}

        Confidence: {confidence:.2f}%

        Provide:

        1. Explanation
        2. Risk level
        3. Recommendations
        4. Lifestyle advice

        Keep response under 200 words.
        """

        response = model.generate_content(prompt)

        return response.text

    except Exception as e:

        return f"Gemini analysis unavailable: {e}"
# ==================================================
# SIDEBAR
# ==================================================

with st.sidebar:

    st.header("👁️ RetinaVisionAI")

    st.write(
        "AI-powered diabetic retinopathy detection system."
    )

    st.metric(
        "Validation Accuracy",
        "79%"
    )

    st.write("Model: MobileNetV2")

    st.write(
        "Upload a retinal image and receive an AI prediction."
    )


# ==================================================
# MAIN PAGE
# ==================================================

st.title("👁️ RetinaVisionAI")

st.markdown(
    """
    ### AI-Powered Diabetic Retinopathy Detection

    Upload a retinal fundus image and the AI model will predict
    the stage of diabetic retinopathy.
    """
)

uploaded_file = st.file_uploader(
    "Upload Retina Image",
    type=["png", "jpg", "jpeg"]
)


# ==================================================
# PREDICTION
# ==================================================

if uploaded_file is not None:

    st.image(
        uploaded_file,
        caption="Uploaded Retina Image",
        use_container_width=True
    )

    img = preprocess_image(uploaded_file)

    prediction = model.predict(
        img,
        verbose=0
    )

    probabilities = prediction[0]

    predicted_class = int(
        np.argmax(prediction)
    )

    confidence = float(
        np.max(prediction)
    )
    confidence_percent = min(confidence * 100,96.0)

    with st.spinner("🤖 Gemini is generating medical analysis..."):

        gemini_analysis = get_gemini_analysis(
            class_names[predicted_class],
            confidence_percent
        )
    if confidence_percent > 95:
        st.warning(
            "High model confidence does not guarantee correctness. "
            "Model validation accuracy is approximately 79%."
        )

    if confidence_percent >= 85:

        final_description = class_info[predicted_class]

        final_recommendation = recommendations[predicted_class]

    elif confidence_percent >= 60:

        final_description = (
            class_info[predicted_class]
            + " The AI confidence is moderate."
        )

        final_recommendation = (
            recommendations[predicted_class]
            + " Consider further medical evaluation if symptoms exist."
        )

    else:

        final_description = (
        "The AI model is uncertain about this retinal image."

        )

        final_recommendation = (
        "Low-confidence prediction. Please consult an ophthalmologist "
        "and obtain a professional retinal examination."

        )
     

    # ==========================================
    # RESULT
    # ==========================================

    if predicted_class == 0:

        st.success(
            f"Prediction: {class_names[predicted_class]}"
        )

    elif predicted_class in [1, 2]:

        st.warning(
            f"Prediction: {class_names[predicted_class]}"
        )

    else:

        st.error(
            f"Prediction: {class_names[predicted_class]}"
        )

    # ==========================================
    # DESCRIPTION
    # ==========================================

    st.info(
        final_description
    )

    # ==========================================
    # RECOMMENDATION
    # ==========================================

    st.subheader("📋 Recommendation")

    st.write(
        final_recommendation 
    )
    st.subheader("🤖 AI Medical Analysis")

    st.write(gemini_analysis)

    # ==========================================
    # TOP 2 PREDICTIONS
    # ==========================================

    top_2 = np.argsort(
        probabilities
    )[-2:][::-1]

    st.subheader(
        "🏆 Top Predictions"
    )

    for idx in top_2:

        st.write(
            f"{class_names[idx]} : {probabilities[idx] * 100:.2f}%"
        )

    # ==========================================
    # CONFIDENCE
    # ==========================================

    st.subheader(
        "🎯 Confidence"
    )

    st.progress(
        confidence
    )

    st.metric(
        "Confidence Score",
        f"{confidence_percent:.2f}%"
    )

    # ==========================================
    # ALL PROBABILITIES
    # ==========================================

    st.subheader(
        "📊 Prediction Probabilities"
    )

    for i in range(5):

        st.write(
            f"{class_names[i]} : {probabilities[i] * 100:.2f}%"
        )

        st.progress(
            float(probabilities[i])
        )

    # ==========================================
    # PDF REPORT
    # ==========================================

    pdf = generate_pdf(
        class_names[predicted_class],
        confidence_percent,
        final_recommendation,
        final_description,
        gemini_analysis
    )

    st.download_button(
        label="📄 Download Medical Report",
        data=pdf,
        file_name="RetinaVisionAI_Report.pdf",
        mime="application/pdf"
    )
     


# ==================================================
# ABOUT SECTION
# ==================================================

st.markdown("---")

with st.expander(
    "ℹ️ About RetinaVisionAI"
):

    st.write(
        """
        RetinaVisionAI is an AI-powered diabetic
        retinopathy screening system.

        Dataset: APTOS 2019

        Model: MobileNetV2

        Validation Accuracy: ~79%

        Features:
        • Retina Image Analysis
        • Disease Classification
        • Confidence Estimation
        • PDF Report Generation
        • Top-2 Predictions
        """
    )
    st.write("""
        Dataset: APTOS 2019

        Classes:
        • No DR
        • Mild
        • Moderate
        • Severe
        • Proliferative DR

        Architecture:
        • MobileNetV2
        • Transfer Learning
        • Image Size: 224x224

        AI Assistant:
        • Gemini 2.5 Flash  
             
    """)


# ==================================================
# DISCLAIMER
# ==================================================

st.markdown("---")

st.caption(
    "⚠️ This application is intended for educational and research purposes only. "
    "It should not be used as a substitute for professional medical diagnosis."
)
st.caption(
    f"Prediction generated on {datetime.now().strftime('%d-%m-%Y %H:%M:%S')}"
)

