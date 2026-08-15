"""
EduTutor AI - Backend
----------------------
Flask backend that powers the "Generate Plan" button on the EduTutor AI
static site (https://bhavana-bayya.github.io/ai-edututor-with-generative-ai/).

The frontend sends a topic the learner wants to study. This script calls an
LLM (Anthropic Claude by default, OpenAI as a drop-in alternative) and
returns a structured, personalized learning plan as JSON:

    {
      "topic": "Linear Algebra",
      "level": "beginner",
      "overview": "...",
      "modules": [
        {
          "title": "...",
          "objectives": ["...", "..."],
          "key_concepts": ["...", "..."],
          "suggested_resources": ["...", "..."],
          "estimated_time": "2 hours"
        }
      ],
      "practice_questions": ["...", "..."]
    }

SETUP
-----
1. pip install -r requirements.txt
2. Set an API key as an environment variable:
       export ANTHROPIC_API_KEY="sk-ant-..."
   (or set OPENAI_API_KEY and switch LLM_PROVIDER below to "openai")
3. Run:
       python app.py
4. The server listens on http://localhost:5000
   POST /generate-plan  with JSON body: {"topic": "Photosynthesis", "level": "beginner"}

Point the frontend's fetch() call (in index.html / script.js) at this
endpoint, e.g.:

    fetch("http://localhost:5000/generate-plan", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ topic: topicInput.value, level: "beginner" })
    })
    .then(res => res.json())
    .then(plan => renderPlan(plan));
"""

import json
import os
import re

from flask import Flask, jsonify, request
from flask_cors import CORS

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

LLM_PROVIDER = os.environ.get("LLM_PROVIDER", "anthropic")  # "anthropic" or "openai"
ANTHROPIC_MODEL = os.environ.get("ANTHROPIC_MODEL", "claude-sonnet-4-6")
OPENAI_MODEL = os.environ.get("OPENAI_MODEL", "gpt-4o-mini")

app = Flask(__name__)
CORS(app)  # allow the GitHub Pages frontend to call this API from the browser


# ---------------------------------------------------------------------------
# Prompt construction
# ---------------------------------------------------------------------------

def build_prompt(topic: str, level: str) -> str:
    return f"""You are an expert curriculum designer building a personalized
learning plan for a student.

Topic: {topic}
Learner level: {level}

Return ONLY valid JSON (no markdown fences, no commentary) matching this
exact shape:

{{
  "topic": "{topic}",
  "level": "{level}",
  "overview": "2-3 sentence overview of what the learner will get out of this plan",
  "modules": [
    {{
      "title": "Module title",
      "objectives": ["objective 1", "objective 2"],
      "key_concepts": ["concept 1", "concept 2", "concept 3"],
      "suggested_resources": ["resource or resource type 1", "resource 2"],
      "estimated_time": "e.g. 2 hours"
    }}
  ],
  "practice_questions": ["question 1", "question 2", "question 3"]
}}

Produce 3 to 5 modules, ordered from foundational to advanced. Keep it
concrete and specific to the topic, not generic filler."""


# ---------------------------------------------------------------------------
# LLM callers
# ---------------------------------------------------------------------------

def call_anthropic(prompt: str) -> str:
    import anthropic

    client = anthropic.Anthropic()  # reads ANTHROPIC_API_KEY from env
    response = client.messages.create(
        model=ANTHROPIC_MODEL,
        max_tokens=2000,
        messages=[{"role": "user", "content": prompt}],
    )
    return "".join(block.text for block in response.content if block.type == "text")


def call_openai(prompt: str) -> str:
    from openai import OpenAI

    client = OpenAI()  # reads OPENAI_API_KEY from env
    response = client.chat.completions.create(
        model=OPENAI_MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.7,
    )
    return response.choices[0].message.content


def call_llm(prompt: str) -> str:
    if LLM_PROVIDER == "openai":
        return call_openai(prompt)
    return call_anthropic(prompt)


def extract_json(text: str) -> dict:
    """LLMs sometimes wrap JSON in markdown fences despite instructions;
    strip those and parse defensively."""
    cleaned = re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.MULTILINE).strip()
    return json.loads(cleaned)


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok", "provider": LLM_PROVIDER})


@app.route("/generate-plan", methods=["POST"])
def generate_plan():
    data = request.get_json(silent=True) or {}
    topic = (data.get("topic") or "").strip()
    level = (data.get("level") or "beginner").strip()

    if not topic:
        return jsonify({"error": "Please provide a 'topic' in the request body."}), 400

    prompt = build_prompt(topic, level)

    try:
        raw = call_llm(prompt)
        plan = extract_json(raw)
    except json.JSONDecodeError:
        return jsonify({"error": "The model returned content that wasn't valid JSON. Try again."}), 502
    except Exception as exc:  # noqa: BLE001 - surface any provider/auth errors to the client
        return jsonify({"error": f"Failed to generate plan: {exc}"}), 500

    return jsonify(plan)


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=True)
