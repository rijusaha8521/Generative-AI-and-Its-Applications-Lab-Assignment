# Generative-AI-and-Its-Applications-Lab-Assignment
# Generative AI and Its Applications

A collection of practical Generative AI experiments and projects developed as part of **ETMMGA304 – Generative AI and Its Applications**.

**University:** K.R. Mangalam University  
**Programme:** Master of Computer Applications (MCA)  
**Author:** Riju Kumar Saha

**Roll NO.:** 2501940018

---

## 📌 Project Overview

This repository contains practical implementations of important Generative AI concepts, including image generation, text generation, transformer models, and multimodal AI.

The project follows the laboratory manual and includes four experiments and one capstone project.

## 🎯 Experiments Included

| Lab | Experiment | Technology |
|---|---|---|
| 1 | Variational Autoencoder for Image Generation | VAE, PyTorch, MNIST |
| 2 | Image Synthesis Using GANs | GAN, PyTorch, Fashion-MNIST |
| 3 | Text Generation Using GPT-2 | Transformers, GPT-2 |
| 4 | Multimodal Prompt-to-Image Generation | Stable Diffusion |
| Capstone | Generative AI Creative Solution | GPT-2, Streamlit |

## 📚 Lab Descriptions

### Lab 1: Variational Autoencoder (VAE)

- Implement a Variational Autoencoder.
- Train the model using the MNIST dataset.
- Understand encoder and decoder architecture.
- Generate new handwritten digit images.
- Visualize reconstructed and generated images.

### Lab 2: Image Synthesis Using GANs

- Implement Generator and Discriminator networks.
- Train a GAN using Fashion-MNIST.
- Generate artificial fashion images.
- Observe generator and discriminator losses.
- Evaluate generated image quality.

### Lab 3: Text Generation Using GPT-2

- Load the pretrained GPT-2 model.
- Generate text using different prompts.
- Explore text decoding strategies.
- Fine-tune GPT-2 using study-tip examples.
- Compare base and fine-tuned model outputs.

### Lab 4: Multimodal Prompt-to-Image Generation

- Use Stable Diffusion for image generation.
- Convert text prompts into images.
- Experiment with different prompts and random seeds.
- Compare generated images.

### Capstone: Generative AI Creative Solution

**Project Name: Study Tip Generator**

The capstone demonstrates a simple AI-powered application that generates study tips based on user-provided topics.

**Features:**
- Enter a study topic.
- Generate AI-based study tips.
- Use a GPT-2 model.
- Display generated text using Streamlit.
- Review generated results.

---

## 🛠️ Tech Stack

| Technology | Purpose |
|---|---|
| Python | Programming language |
| PyTorch | Deep learning framework |
| Torchvision | Image datasets |
| NumPy | Numerical operations |
| Pandas | Data handling |
| Matplotlib | Data visualization |
| Hugging Face Transformers | GPT-2 text generation |
| Hugging Face Diffusers | Stable Diffusion |
| Streamlit | Web application |
| Google Colab | Experiment environment |
| Git and GitHub | Version control |

---


## 📂 Repository Structure

```text
generative-ai-lab/
│
├── README.md
│
│   ├── 01_vae_mnist.py
│   ├── 02_gan_fashion_mnist.py
│   ├── 03_gpt2_generation_finetuning.py
│   └── 04_stable_diffusion_prompts.py
│
├── capstone/
│   └── app.py
│
└── lab_outputs/
    ├── VAE generated images
    ├── GAN generated images
    ├── GPT-2 model files
    └── Stable Diffusion images
```

*The `lab_outputs` folder is created when experiments are executed. Generated files and model checkpoints may be excluded from GitHub.*

---

## 📊 Learning Outcomes

- Understand the fundamentals of Generative AI.
- Implement VAE and GAN architectures.
- Generate text using Transformer models.
- Generate images using Stable Diffusion.
- Evaluate and compare generated outputs.
- Develop a simple Generative AI application.
- Understand responsible and ethical AI usage.

---

## ⚙️ Requirements

- Python 3.10 or later.
- Internet connection for downloading datasets and pretrained models.
- Google Colab or a local Python environment.
- GPU recommended for model training and Stable Diffusion.

---

## ⚠️ Important Notes

- Training results may vary depending on hardware and parameters.
- Stable Diffusion requires significant computing resources.
- Generated outputs should be reviewed before use.
- Do not upload private information, API keys, or credentials to GitHub.
- Check model licenses and usage conditions before redistribution.

---

## 📖 References

- [PyTorch Documentation](https://pytorch.org/docs/stable/index.html)
- [Torchvision Documentation](https://pytorch.org/vision/stable/index.html)
- [Hugging Face Transformers](https://huggingface.co/docs/transformers)
- [Hugging Face Diffusers](https://huggingface.co/docs/diffusers)
- [GPT-2 Model](https://huggingface.co/openai-community/gpt2)
- [Stable Diffusion](https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5)
- [Streamlit Documentation](https://docs.streamlit.io/)

---

## 👨‍💻 Author

**Riju Kumar Saha**

**2501940018**

Generative AI and Its Applications  
ETMMGA304 – MCA  
K.R. Mangalam University

---

⭐ If you find this repository useful, consider giving it a star!
