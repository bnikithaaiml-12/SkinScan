import gradio as gr
import numpy as np
import tensorflow as tf
from pathlib import Path

MODEL_PATH = Path(__file__).parent / "best_model.keras"

# Load the trained model once when the Space starts.
model = tf.keras.models.load_model(MODEL_PATH, compile=False)

CLASS_NAMES = [
    "Acne",
    "Bullous",
    "Eczema",
    "Infestations_Bites",
    "Vitiligo",
]

def predict_skin_disease(image):
    if image is None:
        return "Please upload a skin image first.", {}

    image = image.convert("RGB").resize((224, 224))
    image_array = np.asarray(image, dtype=np.float32) / 255.0
    image_array = np.expand_dims(image_array, axis=0)

    probabilities = model.predict(image_array, verbose=0)[0]
    scores = {
        CLASS_NAMES[i].replace("_", " "): float(probabilities[i])
        for i in range(len(CLASS_NAMES))
    }

    best_index = int(np.argmax(probabilities))
    predicted_class = CLASS_NAMES[best_index].replace("_", " ")
    confidence = float(probabilities[best_index]) * 100

    result = (
        f"Predicted Condition: {predicted_class}\n"
        f"Model Confidence: {confidence:.2f}%\n\n"
        "This is an experimental AI prediction, not a medical diagnosis."
    )
    return result, scores

custom_css = """
.gradio-container {max-width: 1100px !important; margin: auto !important;}
#header {
    background: linear-gradient(120deg, #0B5ED7, #12A4B0);
    padding: 24px; border-radius: 16px; color: white; text-align: center;
}
#header h1, #header h2, #header p {color: white !important;}
"""

with gr.Blocks(
    title="SkinScan | AI Skin Condition Classification",
    theme=gr.themes.Soft(primary_hue="blue"),
    css=custom_css
) as demo:
    gr.Markdown(
        "# 🩺 SkinScan\n### AI-Powered Skin Condition Classification",
        elem_id="header"
    )
    gr.Markdown(
        "Upload a skin image to see the model's predicted category.\n\n"
        "**Supported categories:** Acne, Bullous, Eczema, "
        "Infestations & Bites, and Vitiligo."
    )

    with gr.Row():
        with gr.Column():
            image_input = gr.Image(
                label="Upload Skin Image",
                type="pil",
                sources=["upload"],
                height=320
            )
            analyze_button = gr.Button("🔍 Analyze Image", variant="primary")
        with gr.Column():
            result_output = gr.Textbox(
                label="Prediction Result",
                lines=5,
                interactive=False
            )
            score_output = gr.Label(
                label="Classification Probabilities",
                num_top_classes=5
            )

    analyze_button.click(
        fn=predict_skin_disease,
        inputs=image_input,
        outputs=[result_output, score_output]
    )
    gr.ClearButton(
        [image_input, result_output, score_output],
        value="🔄 Reset"
    )

    gr.Markdown(
        "**Medical disclaimer:** SkinScan is an educational project. "
        "Its predictions may be incorrect and must not be used to diagnose, "
        "rule out, or treat a medical condition. Consult a qualified "
        "healthcare professional for medical advice."
    )
    gr.Markdown("**SkinScan | VGG16 Transfer Learning | Academic Project**")

if __name__ == "__main__":
    demo.launch()
