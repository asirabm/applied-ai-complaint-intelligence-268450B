"""Bedrock complaint enrichment with input/output Guardrail screening."""

import json
import math
import os
from pathlib import Path

import boto3
from botocore.exceptions import BotoCoreError, ClientError


MODEL_ID = os.getenv("BEDROCK_MODEL_ID", "apac.amazon.nova-lite-v1:0")
GUARDRAIL_ID = os.getenv("BEDROCK_GUARDRAIL_ID")
GUARDRAIL_VERSION = os.getenv("BEDROCK_GUARDRAIL_VERSION", "1")
REGION = os.getenv("AWS_REGION", "ap-south-1")
PROMPT_PATH = Path(__file__).with_name("bedrock-prompt.txt")


class AnalysisError(Exception):
    """Raised when Bedrock enrichment cannot safely complete."""


def create_client():
    """Create a Bedrock Runtime client using the configured AWS credentials."""
    session = boto3.Session(region_name=REGION)
    return session.client("bedrock-runtime")


def screen_text(client, text, source):
    """Screen complaint input or model output using the published Guardrail."""
    if not GUARDRAIL_ID or not GUARDRAIL_VERSION:
        raise AnalysisError("Bedrock Guardrail ID and version must be configured.")

    if source not in {"INPUT", "OUTPUT"}:
        raise AnalysisError("Guardrail source must be INPUT or OUTPUT.")

    response = client.apply_guardrail(
        guardrailIdentifier=GUARDRAIL_ID,
        guardrailVersion=GUARDRAIL_VERSION,
        source=source,
        content=[{"text": {"text": text}}],
    )

    if response.get("action") != "NONE":
        raise AnalysisError(f"Guardrail blocked {source.lower()} content.")

    return response


def validate_analysis(data):
    """Validate the model's structured analysis."""
    if not isinstance(data, dict):
        raise AnalysisError("Model response must be a JSON object.")

    expected = {
        "sentiment",
        "urgency",
        "piiDetected",
        "summary",
        "recommendedAction",
    }

    if set(data.keys()) != expected:
        raise AnalysisError("Model response contains missing or unexpected fields.")

    if not isinstance(data["sentiment"], str) or data["sentiment"] not in {
        "positive", "neutral", "negative"
    }:
        raise AnalysisError("Invalid sentiment value.")

    if not isinstance(data["urgency"], str) or data["urgency"] not in {
        "low", "medium", "high"
    }:
        raise AnalysisError("Invalid urgency value.")

    if not isinstance(data["piiDetected"], bool):
        raise AnalysisError("piiDetected must be a boolean.")

    if (
        not isinstance(data["summary"], str)
        or not data["summary"].strip()
        or len(data["summary"].split()) > 30
    ):
        raise AnalysisError("Summary must be a non-empty string of at most 30 words.")

    if (
        not isinstance(data["recommendedAction"], str)
        or not data["recommendedAction"].strip()
        or len(data["recommendedAction"].split()) > 20
    ):
        raise AnalysisError(
            "Recommended action must be a non-empty string of at most 20 words."
        )

    return data


def analyze_complaint(complaint, classification):
    """Enrich an existing SageMaker classification with Bedrock analysis."""
    if not isinstance(complaint, str) or not complaint.strip():
        raise ValueError("complaint must be a non-empty string.")

    if not isinstance(classification, dict):
        raise ValueError("classification must be a dictionary.")

    required = {"category", "score", "modelVersion"}
    if set(classification) != required:
        raise ValueError("classification must contain exactly category, score and modelVersion.")

    if not isinstance(classification["category"], str) or classification["category"] not in {"billing", "delivery", "service", "technical"}:
        raise ValueError("classification category is invalid.")

    score = classification["score"]
    if isinstance(score, bool) or not isinstance(score, (int, float)) or not math.isfinite(score) or not 0 <= score <= 1:
        raise ValueError("classification score must be a number between 0 and 1.")

    if not isinstance(classification["modelVersion"], str) or not classification["modelVersion"].strip():
        raise ValueError("classification modelVersion must be a non-empty string.")

    try:
        prompt_template = PROMPT_PATH.read_text(encoding="utf-8")
        prompt = f"{prompt_template}\n\nComplaint:\n{complaint}"

        client = create_client()

        # Screen the complaint before sending it to the foundation model.
        screen_text(client, complaint, "INPUT")

        response = client.converse(
            modelId=MODEL_ID,
            messages=[
                {
                    "role": "user",
                    "content": [{"text": prompt}],
                }
            ],
            inferenceConfig={
                "maxTokens": 300,
                "temperature": 0,
            },
        )

        model_text = response["output"]["message"]["content"][0]["text"]
        analysis = validate_analysis(json.loads(model_text))

        # Screen the generated analysis before returning it.
        screen_text(client, json.dumps(analysis), "OUTPUT")

        return {
            "status": "SUCCESS",
            "classification": classification,
            "analysis": analysis,
            "modelId": MODEL_ID,
            "guardrailVersion": GUARDRAIL_VERSION,
            "usage": response.get("usage", {}),
        }

    except (ClientError, BotoCoreError, KeyError, IndexError,
            TypeError, AttributeError, json.JSONDecodeError,
            AnalysisError, OSError) as error:
        return {
            "status": "ENRICHMENT_FAILED",
            "classification": classification,
            "analysis": None,
            "error": str(error),
            "modelId": MODEL_ID,
            "guardrailVersion": GUARDRAIL_VERSION,
        }


if __name__ == "__main__":
    print("Bedrock analyzer module loaded.")
