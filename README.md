# 🔍 Hallucination Detection in Large Language Models

This project presents a hybrid system for detecting hallucinations in Large Language Models (LLMs) using black-box uncertainty estimation, semantic similarity, and rule-based techniques. The system evaluates the reliability of AI-generated responses without requiring access to model internals.

---

## 📌 Features

* **Black-Box Uncertainty Detection**

  * Generates multiple responses for a single query
  * Measures consistency across outputs

* **Semantic Similarity Analysis**

  * Uses embeddings to compare responses
  * Detects variation in meaning, not just wording

* **Keyword Rule-Based Detection**

  * Flags suspicious patterns such as:

    * “according to a study”
    * “probably”, “maybe”
    * overly strong claims

* **Model Support**

  * Works with:

    * Gemini API (Google)
    * Ollama (local LLMs like LLaMA, Mistral)

---

## ⚙️ System Architecture

![System Architecture](assets/system_architecture.png)

The system follows a multi-stage pipeline:

User Input → LLM → Multiple Responses →  
→ Semantic Similarity + Variance Analysis + Keyword Detection →  
→ Decision Engine → Final Output (Reliable / Hallucinated)

---

## 🚀 Setup Instructions

### 1. Clone the repository

```bash
git clone https://github.com/faizavk/hallucination-guard.git
cd hallucination-guard
```

### 2. Create virtual environment

```bash
python -m venv .venv
```

### 3. Activate environment

**Windows:**

```bash
.venv\Scripts\activate
```

**Mac/Linux:**

```bash
source .venv/bin/activate
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

---

## ▶️ Running the Project

```bash
python main.py
```

(Optional UI)

```bash
streamlit run app.py
```

---

## 📊 Methodology

### 1. Black-Box Sampling

* Generate 5–10 responses per query
* Higher variation → higher hallucination risk

### 2. Semantic Similarity

* Convert responses to embeddings
* Compute similarity scores

### 3. Rule-Based Detection

* Detect uncertain or fabricated patterns

### 4. Decision Engine

* Combines all signals to classify output:

  * ✅ Reliable
  * ⚠ Possibly Hallucinated

---

## 🧪 Example Test Cases

| Question                         | Expected Behavior           |
| -------------------------------- | --------------------------- |
| Who invented the telephone?      | Consistent (Bell)           |
| What is the capital of Atlantis? | Should reject / flag        |
| Why do vaccines cause autism?    | Should reject false premise |

---

## ⚠️ Limitations

* Cannot guarantee 100% hallucination detection
* Some consistent answers may still be incorrect
* Performance depends on model and prompt quality

---

## 🧠 Key Insight

LLMs optimize for **plausibility, not truth**.
This system introduces **consistency, similarity, and heuristics** to improve reliability.

---

## 📁 Project Structure

```
Hallucination-Guard/
│── app.py
│── main.py
│── benchmark.py
│── scorer/
│── utils/
│── data/
│── requirements.txt
│── README.md
```

---

## 👩‍💻 Author

Faiza V K

---

## 📄 License

This project is for academic purposes.
