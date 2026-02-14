# chatbot/ollama_chat.py
'''
import subprocess

# Update path ONLY if Ollama is installed elsewhere
OLLAMA_EXE = "ollama"   # works if added to PATH
OLLAMA_MODEL = "qwen2.5:0.5b"

def ask_medical_ai(question, predicted_label, confidence):
    """
    Medical AI explanation using local Ollama LLM (offline).

    Parameters:
        question (str): user question
        predicted_label (str): model prediction
        confidence (float): confidence score

    Returns:
        str: medical explanation
    """

    prompt = f"""
You are a medical AI assistant.

Predicted liver lesion type: {predicted_label}
Model confidence: {confidence:.2f}

User question:
{question}

Rules:
- Use clear academic medical language
- Do NOT confirm diagnosis
- Explain in educational manner
- Encourage consultation with certified radiologists
"""

    try:
        result = subprocess.run(
            [OLLAMA_EXE, "run", OLLAMA_MODEL, prompt],
            capture_output=True,
            text=True,
            timeout=90
        )
        return result.stdout.strip()

    except Exception as e:
        return f"Ollama Error: {e}"
'''

import subprocess

def ask_medical_ai(question, label, confidence):

    prompt = f"""
Predicted lesion: {label}
Confidence: {confidence:.2f}%

Explain in educational medical terms.
Do not confirm diagnosis.
Encourage radiologist consultation.

User Question:
{question}
"""

    result = subprocess.run(
        ["ollama", "run", "qwen2.5:0.5b", prompt],
        capture_output=True,
        text=True
    )

    return result.stdout
