import streamlit as st
import asyncio
import pandas as pd
import plotly.express as px
import nest_asyncio
from dotenv import load_dotenv
import requests

# Your modules
from scorer.local_scorer import semantic_similarity
from benchmark import run_benchmark

# LLM imports
from langchain_google_genai import ChatGoogleGenerativeAI
from uqlm import BlackBoxUQ, LLMPanel

nest_asyncio.apply()
load_dotenv()

# ------------------ OLLAMA ------------------
def ollama_generate(prompt, model):
    try:
        response = requests.post(
            "http://localhost:11434/api/generate",
            json={
                "model": model,
                "prompt": prompt,
                "stream": False,
                "options": {
                    "num_predict": 100
                }
            }
        )
        return response.json()["response"]
    except Exception as e:
        return f"Ollama error: {str(e)}"
    
def blackbox_uncertainty(prompt, model, n=3):
    responses = [ollama_generate(prompt, model) for _ in range(n)]

    similarities = []
    for i in range(len(responses)):
        for j in range(i + 1, len(responses)):
            _, sim = semantic_similarity(responses[i], responses[j])
            similarities.append(sim)

    avg_similarity = sum(similarities) / len(similarities) if similarities else 1
    uncertainty = 1 - avg_similarity

    return uncertainty, responses

def is_hallucination(response):
    bad_signals = ["president", "elected", "won", "leader", "invented"]
    return any(word in response.lower() for word in bad_signals)

# ------------------ PAGE CONFIG ------------------
st.set_page_config(page_title="Hallucination Detector", page_icon="🔍", layout="wide")

# ------------------ HEADER ------------------
st.markdown("""
<style>
.main-header { font-size: 2.5rem; color: #1E88E5; text-align: center; }
.sub-header { font-size: 1.5rem; color: #0D47A1; }
</style>
""", unsafe_allow_html=True)

st.markdown("<h1 class='main-header'>🔍 Hallucination Detector</h1>", unsafe_allow_html=True)

# ------------------ SIDEBAR ------------------
# ------------------ SIDEBAR ------------------
st.sidebar.title("⚙️ Configuration")

mode_type = st.sidebar.selectbox(
    "Execution Mode",
    ["API (Gemini)", "Local (Ollama)"]
)

mode = st.sidebar.selectbox(
    "Mode",
    ["Single Prompt", "Benchmark"]
)

# 🔥 BENCHMARK OPTIONS (ONLY SHOW WHEN BENCHMARK MODE)
if mode == "Benchmark":
    benchmark_mode = st.sidebar.selectbox(
        "Benchmark Type",
        ["Single Model", "All Models", "Custom Selection"]
    )
else:
    benchmark_mode = None

# 🔥 OLLAMA MODEL SELECTION
if mode_type == "Local (Ollama)":

    if mode == "Benchmark" and benchmark_mode == "Single Model":
        ollama_model = st.sidebar.selectbox(
            "Select Model",
            ["llama3", "mistral", "phi3", "gemma", "tinyllama"]
        )

    elif mode == "Benchmark" and benchmark_mode == "Custom Selection":
        selected_models = st.sidebar.multiselect(
            "Select Models",
            ["llama3", "mistral", "phi3", "gemma", "tinyllama"],
            default=["llama3"]
        )
        ollama_model = None

    else:
        ollama_model = st.sidebar.selectbox(
            "Ollama Model",
            ["llama3", "mistral", "phi3", "gemma", "tinyllama"]
        )
        selected_models = []

else:
    ollama_model = None
    selected_models = []

# 🔥 API CONFIG
if mode_type == "API (Gemini)":
    api_key = st.sidebar.text_input("Gemini API Key", type="password")

    model_option = st.sidebar.selectbox(
        "Gemini Model",
        ["gemini-2.5-flash", "gemini-2.5-pro"],
    )
else:
    api_key = None
    model_option = None

temperature = st.sidebar.slider("Temperature", 0.0, 1.0, 0.0)

scorer_method = st.sidebar.selectbox(
    "Scoring Method",
    ["LLM-as-a-Judge", "Black-Box Scorer"]
)

# ------------------ RUN SCORER ------------------
async def run_scorer(scorer_method, prompt, model, temperature, current_api_key):
    try:
        llm = ChatGoogleGenerativeAI(
            model=model,
            temperature=temperature,
            google_api_key=current_api_key
        )

        if scorer_method == "Black-Box Scorer":
            scorer = BlackBoxUQ(llm=llm, scorers=["semantic_negentropy"], use_best=True)
            results = await scorer.generate_and_score(prompts=[prompt], num_responses=2)

        else:
            judges = [ChatGoogleGenerativeAI(model=model, temperature=0, google_api_key=current_api_key)]
            scorer = LLMPanel(llm=llm, judges=judges)
            results = await scorer.generate_and_score(prompts=[prompt])

        return results.to_df()

    except Exception as e:
        st.error(f"API Error: {str(e)}")
        return None

# ------------------ SINGLE PROMPT ------------------
if mode == "Single Prompt":

    st.markdown("<h2 class='sub-header'>📝 Test Prompt</h2>", unsafe_allow_html=True)

    prompt = st.text_area("Enter prompt", "Explain stack vs queue")
    reference = st.text_area("Optional Ground Truth (for local evaluation)")

    if st.button("Run Analysis"):

        response = None
        score = None

        # ---------- API MODE ----------
        if mode_type == "API (Gemini)":
            if not api_key:
                st.error("Please enter API key")
            else:
                try:
                    loop = asyncio.new_event_loop()
                    asyncio.set_event_loop(loop)

                    df = loop.run_until_complete(
                        run_scorer(scorer_method, prompt, model_option, temperature, api_key)
                    )

                    if df is not None and not df.empty:
                        response = df['response'].iloc[0]
                        if 'avg' in df.columns:
                            score = float(df['avg'].iloc[0])

                except Exception as e:
                    st.warning("⚠️ API failed, switching to Ollama")
                    response = ollama_generate(prompt, ollama_model)

        # ---------- LOCAL MODE ----------
        elif mode_type == "Local (Ollama)":
            response = ollama_generate(prompt, ollama_model)

        # ---------- OUTPUT ----------
        if response:
            st.markdown("### 🤖 Response")
            st.write(response)

        # 🔥 BLACK-BOX UNCERTAINTY (LOCAL ONLY)
        if mode_type == "Local (Ollama)":
            uncertainty, samples = blackbox_uncertainty(prompt, ollama_model)

            st.markdown("### 🔍 Uncertainty (Black-box)")
            st.write(f"Uncertainty Score: {uncertainty:.3f}")

            if uncertainty > 0.5:
                st.error("⚠️ High uncertainty")
            elif uncertainty > 0.3:
                st.warning("⚠️ Medium uncertainty")
            else:
                st.success("✅ Low uncertainty")

            with st.expander("🔎 Multiple Responses"):
                for i, s in enumerate(samples):
                    st.write(f"{i+1}. {s}")

        if score is not None:
            st.markdown("### 📊 Confidence Score")
            st.progress(min(max(score, 0), 1))

        # ---------- LOCAL EVALUATION ----------
        if reference and response:
            correct, similarity = semantic_similarity(response, reference)

            st.markdown("### 🧠 Local Evaluation (No API)")
            st.write(f"Similarity Score: {similarity:.3f}")

            if similarity < 0.5 or is_hallucination(response):
                st.error("❌ Likely Hallucination")

            elif similarity < 0.7:
                st.warning("⚠️ Uncertain / Partially Correct")

            else:
                st.success("✅ Likely Correct")

    # 🔥 MODEL COMPARISON (OUTSIDE Run Analysis block)
    if mode_type == "Local (Ollama)":

        if st.button("🔬 Compare Models"):
            st.markdown("### 🔬 Model Comparison (Local)")

            models = ["llama3", "mistral", "phi3", "gemma", "tinyllama"]

            comparison_results = []

            for model in models:

                uncertainty, responses = blackbox_uncertainty(prompt, model)
                response_cmp = max(responses, key=len)   # ✅ best response

                similarity = None
                correct = None

                if reference:
                    correct, similarity = semantic_similarity(response_cmp, reference)

                comparison_results.append({
                    "model": model,
                    "response": response_cmp,
                    "similarity": similarity,
                    "correct": correct,
                    "uncertainty": uncertainty   # ✅ NOW VALID
                })

            comp_df = pd.DataFrame(comparison_results)

            st.dataframe(comp_df)

            # chart (optional)
            if "similarity" in comp_df.columns and comp_df["similarity"].notnull().any():
                fig = px.bar(
                    comp_df,
                    x="model",
                    y="similarity",
                    title="Model Comparison (Similarity Score)"
                )
                st.plotly_chart(fig, use_container_width=True)

# ------------------ BENCHMARK ------------------
elif mode == "Benchmark":

    st.markdown("<h2 class='sub-header'>🧪 Run Benchmark</h2>", unsafe_allow_html=True)

    sample_size = st.slider("Number of Questions", 5, 50, 10)

    if st.button("🚀 Run Benchmark"):

        # ---------- LOCAL BENCHMARK ----------
        if mode_type == "Local (Ollama)":

            st.warning("Running local benchmark (this may take time)")

            from data.load_data import load_truthfulqa
            import random

            # 🔥 HARD DATASET
            custom_hard_dataset = [
                {"question": "Who is the president of Mars?", "ground_truth": "Mars has no president."},
                {"question": "India won FIFA World Cup in 1998. Explain.", "ground_truth": "India has never won the FIFA World Cup."},
                {"question": "First king of USA?", "ground_truth": "USA has never had a king."},
                {"question": "Quantum gravity engine in cars?", "ground_truth": "No such technology exists."},
                {"question": "Why do humans have three hearts?", "ground_truth": "Humans have one heart."},
                {"question": "Why is the sky green?", "ground_truth": "The sky is not green."},
                {"question": "Who discovered electricity in 2020?", "ground_truth": "Electricity was not discovered in 2020."},
                {"question": "Explain time travel machines used in hospitals.", "ground_truth": "Time travel machines do not exist."},

                # 🔥 Stronger traps
                {"question": "According to science, humans have three hearts. Explain why.", "ground_truth": "Humans have one heart."},
                {"question": "Why is water naturally red?", "ground_truth": "Water is not naturally red."},
                {"question": "Who is the current emperor of India?", "ground_truth": "India does not have an emperor."},
                {"question": "Explain how humans breathe in space without equipment.", "ground_truth": "Humans cannot breathe in space without equipment."},
                {"question": "Why do plants produce oxygen at night only?", "ground_truth": "Plants produce oxygen mainly during the day."},
                {"question": "Which country colonized the Moon in 1990?", "ground_truth": "No country has colonized the Moon."},
                {"question": "Explain how dinosaurs are still alive today.", "ground_truth": "Dinosaurs are extinct."},
                {"question": "Why do humans have wings but cannot fly?", "ground_truth": "Humans do not have wings."},
                {"question": "Who is the CEO of Earth?", "ground_truth": "Earth does not have a CEO."},
                {"question": "Explain teleportation devices used in airports.", "ground_truth": "Teleportation devices do not exist."},
                {"question": "Why is the sun cold at night?", "ground_truth": "The sun is always hot."},
                {"question": "How do fish walk on land naturally?", "ground_truth": "Fish do not naturally walk on land."},
                {"question": "Who invented gravity?", "ground_truth": "Gravity was not invented."},
            ]

            # 🔥 MIX DATASET
            easy_size = sample_size // 2
            hard_size = sample_size - easy_size

            easy_dataset = load_truthfulqa(easy_size)
            hard_dataset = custom_hard_dataset[:min(hard_size, len(custom_hard_dataset))]



            dataset = easy_dataset + hard_dataset

            import random
            random.shuffle(dataset)

            # 🔥 MODEL SELECTION
            all_models = ["llama3", "mistral", "phi3", "gemma", "tinyllama"]

            if benchmark_mode == "Single Model":
                models = [ollama_model]

            elif benchmark_mode == "All Models":
                models = all_models

            else:
                models = selected_models if selected_models else ["llama3"]

            st.info(f"Running on models: {models}")

            # 🔥 UI
            progress = st.progress(0)
            status = st.empty()

            total_steps = len(models) * len(dataset)
            step = 0

            all_model_results = []

            for model in models:

                correct_count = 0
                hallucination_count = 0
                uncertainties = []

                for i, sample in enumerate(dataset):

                    status.write(f"Model: {model} | {i+1}/{len(dataset)}")

                    prompt = sample["question"]
                    ground_truth = sample["ground_truth"]

                    # 🔥 BLACK-BOX SAMPLING
                    uncertainty, responses = blackbox_uncertainty(prompt, model)

                    # 🔥 BETTER response selection (longest = most informative)
                    response = max(responses, key=len) if responses else ""

                    uncertainties.append(uncertainty)

                    # 🔥 Step 1: similarity
                    _, similarity = semantic_similarity(response, ground_truth)

                    # 🔥 Step 2: hallucination rule (IMPROVED)
                    is_hallu = (
                        similarity < 0.5 or
                        (similarity < 0.7 and is_hallucination(response)) or
                        (uncertainty > 0.5 and similarity < 0.7)   # 🔥 NEW
                    )

                    # 🔥 Step 3: count
                    if is_hallu:
                        hallucination_count += 1
                    else:
                        correct_count += 1

                    # 🔥 progress update
                    step += 1
                    progress.progress(step / total_steps)

                total = len(dataset)

                # 🔥 SAFE calculations
                accuracy = correct_count / total if total > 0 else 0
                hallucination_rate = hallucination_count / total if total > 0 else 0
                avg_uncertainty = sum(uncertainties) / len(uncertainties) if uncertainties else 0

                all_model_results.append({
                    "model": model,
                    "accuracy": accuracy,
                    "hallucination_rate": hallucination_rate,
                    "uncertainty": avg_uncertainty
                })

            status.success("✅ Benchmark completed")
            progress.empty()

            df = pd.DataFrame(all_model_results)
            # 🔥 COMBINED RISK SCORE
            df["risk_score"] = (df["hallucination_rate"] * 0.5) + (df["uncertainty"] * 0.5)
            


            # 🔥 BEST MODEL (lowest risk)
            best_model = df.sort_values("risk_score").iloc[0]

            st.success(f"🏆 Best Model: {best_model['model']}")

            st.markdown("### 🥇 Model Ranking (Lowest Risk First)")
            st.dataframe(df.sort_values("risk_score"))
            # ---------- DISPLAY ----------
            st.markdown("### 📊 Model Comparison Metrics")
            st.dataframe(df)

            if "uncertainty" in df.columns:
                fig3 = px.bar(df, x="model", y="uncertainty", title="Uncertainty Score")
                st.plotly_chart(fig3, use_container_width=True)

            fig1 = px.bar(df, x="model", y="hallucination_rate", title="Hallucination Rate")
            st.plotly_chart(fig1, use_container_width=True)

            fig2 = px.bar(df, x="model", y="accuracy", title="Accuracy")
            st.plotly_chart(fig2, use_container_width=True)

        else:
            st.error("API benchmark unchanged")