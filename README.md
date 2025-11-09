# 🧠 NLP Tokenizer & Embedding Playground (BERT)

A simple, beginner-friendly project to **explore how BERT works under the hood** — from tokenization and embeddings to attention and layer behaviors.  
This playground helps you **see** what happens inside the model instead of treating it like a black box.

---

## 💬 About

This repository was created to help students, developers, and researchers build an intuitive understanding of how BERT represents language.
By experimenting with real examples, you’ll see how tokens become vectors, how attention works, and how context shapes meaning in Transformer models.

---

## ✨ What You’ll Learn

- 🔤 **WordPiece Tokenization** — how complex words like `internationalization` get split into subwords such as `["international", "##ization"]`.
- 📦 **Static Embeddings** — explore how tokens are represented before context is added.
- 🌐 **Contextual Embeddings** — see how a word’s meaning changes depending on its sentence.
- 📊 **Cosine Similarity Matrix** — visualize how closely tokens relate inside a sentence.
- 🎯 **Self-Attention Heatmap** — see which tokens “pay attention” to others.
- 🧩 **Layer Probing** — compare early vs. late layers to understand how BERT builds meaning.
- 🧠 **Nearest Neighbors** — find the most similar tokens within the embedding space.

---

## ⚡ Quick Start (Google Colab)

If you’re using **Google Colab**, follow these simple steps:

1. Open a new notebook.  
2. Go to **Runtime → Change runtime type → GPU** (T4 GPU works perfectly).  
3. Install the required packages:
   ```python
   !pip -q install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
   !pip -q install transformers scikit-learn matplotlib numpy

---

## 📂 Project Structure

    nlp-tokenizer-embedding-playground/
    │
    ├── src/
    │   └── playground.py         # Main script: tokenization, embeddings, attention, visualization
    ├── requirements.txt          # Dependencies
    ├── README.md                 # Project overview (this file)
    └── .gitignore                # Cache & environment ignores

---

## 📜 License

This project is released under the MIT License — you’re free to use, modify, and share it for learning or research.

🌟 If this project helped you learn something, please consider giving it a ⭐ on GitHub!