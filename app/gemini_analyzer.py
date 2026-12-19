import os
from dotenv import load_dotenv
from google import genai

load_dotenv()

_client = None


def _get_client():
    global _client
    if _client is None:
        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise RuntimeError("GEMINI_API_KEY environment variable is not set.")
        _client = genai.Client(api_key=api_key)
    return _client


def analyze_claim(bill, policy):
    """Analyse a hospital bill against retrieved insurance policy clauses."""

    client = _get_client()

    prompt = f"""
    You are MEDIRECOVER AI, a medical insurance claim analysis assistant.

    Analyse the hospital bill using ONLY the supplied policy evidence.

    HOSPITAL BILL:
    {bill}

    RETRIEVED INSURANCE POLICY CLAUSES:
    {policy}

    Prepare a structured preliminary claim assessment:

    1. Patient and hospital details
    2. Total hospital bill amount
    3. Potentially covered expenses
    4. Potentially non-covered expenses
    5. Applicable policy exclusions
    6. Room rent limits and sub-limits
    7. Deductibles and co-payment
    8. Missing documents or information
    9. Potential reasons for claim deductions
    10. Preliminary claim assessment

    IMPORTANT:
    - Do not invent policy conditions.
    - Do not assume missing information.
    - Explain which policy clauses support your findings.
    - Distinguish confirmed facts from assumptions.
    - Do not guarantee insurance approval.
    - State that human verification is required.
    """

    response = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=prompt
    )

    return response.text