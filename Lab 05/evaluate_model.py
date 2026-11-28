
import torch
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM
)

# -------------------------------
# Configuration
# -------------------------------

BASE_MODEL = "openai-community/gpt2"

TUNED_MODEL = "lab_outputs/study_tip_gpt2"

HELD_OUT_TOPICS = [
    "recursion",
    "matrices",
    "binary search"
]

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Device:", device)

# -------------------------------
# Load Tokenizer
# -------------------------------

tokenizer = AutoTokenizer.from_pretrained(
    TUNED_MODEL
)

tokenizer.pad_token = tokenizer.eos_token

# -------------------------------
# Load Base Model
# -------------------------------

print("Loading base GPT-2...")

base_model = AutoModelForCausalLM.from_pretrained(
    BASE_MODEL
).to(device)

base_model.eval()

# -------------------------------
# Load Fine-Tuned Model
# -------------------------------

print("Loading fine-tuned GPT-2...")

tuned_model = AutoModelForCausalLM.from_pretrained(
    TUNED_MODEL
).to(device)

tuned_model.eval()

# -------------------------------
# Text Generation Function
# -------------------------------

def generate_tip(model, topic):

    prompt = f"Topic: {topic}\nStudy tip:"

    inputs = tokenizer(
        prompt,
        return_tensors="pt"
    ).to(device)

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

    return tokenizer.decode(
        generated_tokens,
        skip_special_tokens=True
    ).strip()

# -------------------------------
# Compare Both Models
# -------------------------------

print("\nBASE MODEL VS FINE-TUNED MODEL\n")

for topic in HELD_OUT_TOPICS:

    print("=" * 60)
    print("TOPIC:", topic)

    base_output = generate_tip(
        base_model,
        topic
    )

    tuned_output = generate_tip(
        tuned_model,
        topic
    )

    print("\nBASE GPT-2:")
    print(base_output)

    print("\nFINE-TUNED GPT-2:")
    print(tuned_output)

    print("\n")
