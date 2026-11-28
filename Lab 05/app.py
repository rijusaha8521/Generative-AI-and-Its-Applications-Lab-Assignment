
from pathlib import Path

import streamlit as st
import torch

from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM
)

# ==================================
# 1. Application Configuration
# ==================================

st.set_page_config(
    page_title="AI Study Tip Generator",
    page_icon="📚",
    layout="centered"
)

MODEL_FOLDER = Path(
    "lab_outputs/study_tip_gpt2"
)

# ==================================
# 2. Custom CSS
# ==================================

st.markdown("""
<style>

.main {
    background-color: #f5f7fb;
}

.title {
    text-align: center;
    color: #243b65;
    font-size: 38px;
    font-weight: bold;
}

.subtitle {
    text-align: center;
    color: #64748b;
    font-size: 16px;
}

.stButton > button {
    width: 100%;
    height: 48px;
    border-radius: 10px;
    background-color: #3157d5;
    color: white;
    font-size: 17px;
    font-weight: bold;
}

.result-box {
    padding: 20px;
    border-radius: 12px;
    background-color: #eef3ff;
    border: 1px solid #cbd8ff;
    color: #243b65;
}

.footer {
    text-align: center;
    color: gray;
    font-size: 13px;
}

</style>
""", unsafe_allow_html=True)

# ==================================
# 3. Header
# ==================================

st.markdown(
    '<div class="title">📚 AI Study Tip Generator</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'Your AI-powered academic study assistant'
    '</div>',
    unsafe_allow_html=True
)

st.write("")

st.info(
    "Enter an academic topic to generate "
    "a short and actionable study tip."
)

# ==================================
# 4. Load Fine-Tuned Model
# ==================================

@st.cache_resource
def load_model(model_folder):

    if not Path(model_folder, "config.json").exists():
        raise FileNotFoundError(
            "Fine-tuned model not found. "
            "Please run train_model.py first."
        )

    tokenizer = AutoTokenizer.from_pretrained(
        model_folder
    )

    tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_folder
    )

    model.eval()

    return tokenizer, model


# ==================================
# 5. Check Model Availability
# ==================================

if not MODEL_FOLDER.exists():

    st.error(
        "Model folder is missing. "
        "Please train the model first."
    )

    st.code("python train_model.py")

    st.stop()

try:

    with st.spinner("Loading AI model..."):

        tokenizer, model = load_model(
            str(MODEL_FOLDER)
        )

except Exception as error:

    st.error(f"Model loading error: {error}")

    st.stop()


# ==================================
# 6. Topic Input
# ==================================

st.subheader("🎯 Enter Your Study Topic")

topic = st.text_input(
    "Study Topic",
    placeholder="Example: Python loops",
    max_chars=120
)

# ==================================
# 7. Generate Study Tip
# ==================================

if st.button("✨ Generate Study Tip"):

    if not topic.strip():

        st.warning(
            "Please enter a study topic first."
        )

    else:

        prompt = (
            "Topic: " + topic.strip()
            + "\nStudy tip:"
        )

        try:

            with st.spinner(
                "Generating your study tip..."
            ):

                inputs = tokenizer(
                    prompt,
                    return_tensors="pt"
                )

                with torch.inference_mode():

                    outputs = model.generate(
                        **inputs,
                        do_sample=False,
                        max_new_tokens=45,
                        pad_token_id=tokenizer.eos_token_id
                    )

                generated_tokens = outputs[
                    0, inputs.input_ids.shape[1]:
                ]

                result = tokenizer.decode(
                    generated_tokens,
                    skip_special_tokens=True
                ).strip()

            if result:

                st.success(
                    "Your study tip is ready!"
                )

                st.markdown(
                    f"""
                    <div class="result-box">
                        <h3>📖 Study Tip</h3>
                        <p>{result}</p>
                    </div>
                    """,
                    unsafe_allow_html=True
                )

            else:

                st.warning(
                    "No text was generated. "
                    "Try a more specific topic."
                )

        except Exception as error:

            st.error(
                f"Generation error: {error}"
            )

# ==================================
# 8. Example Topics
# ==================================

st.divider()

st.subheader("💡 Example Topics")

examples = [
    "Python loops",
    "Graph theory",
    "Recursion",
    "Sorting algorithms",
    "Probability",
    "Matrices"
]

st.write(
    "Try entering one of these topics:"
)

st.write(" | ".join(examples))

# ==================================
# 9. Responsible AI Notice
# ==================================

st.divider()

st.caption(
    "⚠️ AI-generated study tips may contain "
    "incorrect information. Review the content "
    "before relying on it for academic work."
)

st.caption(
    "This application is a Generative AI "
    "academic demonstration."
)

# ==================================
# 10. Footer
# ==================================

st.markdown(
    '<div class="footer">'
    'Developed by Riju Saha | '
    'Generative AI Capstone Project'
    '</div>',
    unsafe_allow_html=True
)
