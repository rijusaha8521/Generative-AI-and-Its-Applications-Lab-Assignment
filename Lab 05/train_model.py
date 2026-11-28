
import json
import torch
from pathlib import Path
from transformers import AutoTokenizer, AutoModelForCausalLM

# -------------------------------
# 1. Configuration
# -------------------------------

MODEL_NAME = "openai-community/gpt2"

DATA_PATH = Path("data/data/study_tips.json")
OUTPUT_DIR = Path("lab_outputs/study_tip_gpt2")

EPOCHS = 3
LEARNING_RATE = 2e-5
MAX_LENGTH = 128
SEED = 42

torch.manual_seed(SEED)

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Using device:", device)

# -------------------------------
# 2. Load Dataset
# -------------------------------

if not DATA_PATH.exists():
    raise FileNotFoundError(
        f"Dataset not found: {DATA_PATH}"
    )

with open(DATA_PATH, "r", encoding="utf-8") as file:
    examples = json.load(file)

if not examples:
    raise ValueError("Dataset is empty.")

print("Number of training examples:", len(examples))

# -------------------------------
# 3. Load Tokenizer
# -------------------------------

print("Loading GPT-2 tokenizer...")

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

# GPT-2 does not have a separate padding token
tokenizer.pad_token = tokenizer.eos_token

# -------------------------------
# 4. Load Pretrained Model
# -------------------------------

print("Loading GPT-2 model...")

model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME
).to(device)

# -------------------------------
# 5. Freeze Model Parameters
# -------------------------------

# Freeze all GPT-2 parameters
model.requires_grad_(False)

# Train only the final Transformer block
model.transformer.h[-1].requires_grad_(True)

trainable_parameters = sum(
    parameter.numel()
    for parameter in model.parameters()
    if parameter.requires_grad
)

print("Trainable parameters:", trainable_parameters)

# -------------------------------
# 6. Optimizer
# -------------------------------

optimizer = torch.optim.AdamW(
    model.transformer.h[-1].parameters(),
    lr=LEARNING_RATE
)

# -------------------------------
# 7. Prepare Training Data
# -------------------------------

training_data = []

for item in examples:

    topic = item["topic"]
    answer = item["tip"]

    prompt = f"Topic: {topic}\nStudy tip:"
    target = " " + answer

    prompt_ids = tokenizer.encode(
        prompt,
        add_special_tokens=False
    )

    target_ids = tokenizer.encode(
        target,
        add_special_tokens=False
    )

    # Add EOS token at the end
    target_ids.append(tokenizer.eos_token_id)

    input_ids = prompt_ids + target_ids

    if len(input_ids) > MAX_LENGTH:
        raise ValueError(
            f"Example is longer than MAX_LENGTH: {topic}"
        )

    # Ignore prompt tokens during loss calculation
    labels = (
        [-100] * len(prompt_ids) + target_ids
    )

    training_data.append({
        "input_ids": torch.tensor(
            [input_ids],
            dtype=torch.long,
            device=device
        ),
        "labels": torch.tensor(
            [labels],
            dtype=torch.long,
            device=device
        )
    })

# -------------------------------
# 8. Fine-Tuning Loop
# -------------------------------

print("\nStarting GPT-2 fine-tuning...\n")

for epoch in range(EPOCHS):

    model.train()

    total_loss = 0.0

    for batch in training_data:

        optimizer.zero_grad()

        outputs = model(
            input_ids=batch["input_ids"],
            labels=batch["labels"]
        )

        loss = outputs.loss

        loss.backward()

        optimizer.step()

        total_loss += loss.item()

    average_loss = total_loss / len(training_data)

    print(
        f"Epoch {epoch + 1}/{EPOCHS} "
        f"- Average Loss: {average_loss:.4f}"
    )

# -------------------------------
# 9. Save Fine-Tuned Model
# -------------------------------

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

model.eval()

model.save_pretrained(
    OUTPUT_DIR,
    safe_serialization=True
)

tokenizer.save_pretrained(
    OUTPUT_DIR
)

print("\nTraining completed successfully!")
print("Model saved at:", OUTPUT_DIR)
