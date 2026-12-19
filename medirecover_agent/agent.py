import os
from dotenv import load_dotenv

from google.adk.agents import Agent

from app.document_reader import read_pdf
from app.vector_store import store_policy
from app.rag import retrieve_policy
from app.gemini_analyzer import analyze_claim
from app.claim_calculator import calculate_claim

load_dotenv()


# TOOL 1: Index insurance policy
def index_policy(
    policy_pdf_path: str,
    policy_id: str,
    patient_id: str
) -> dict:
    """Read an insurance policy PDF and store its clauses in ChromaDB."""

    pages = read_pdf(policy_pdf_path)

    policy_text = "\n".join(
        page["text"] for page in pages
    )

    chunk_size = 800
    overlap = 100

    chunks = [
        policy_text[i:i + chunk_size]
        for i in range(0, len(policy_text), chunk_size - overlap)
        if policy_text[i:i + chunk_size].strip()
    ]

    print(f"Policy ID: {policy_id}")
    print(f"Total policy chunks created: {len(chunks)}")

    result = store_policy(
        chunks,
        policy_id,
        patient_id
    )

    return result


# TOOL 2: Analyse hospital bill using RAG
def assess_claim(
    hospital_bill_pdf_path: str,
    policy_id: str
) -> dict:
    """Read hospital bill, retrieve policy clauses and analyse the claim."""

    pages = read_pdf(hospital_bill_pdf_path)

    bill_text = "\n".join(
        page["text"] for page in pages
    )

    query = (
        "Find coverage, exclusions, room rent limits, "
        "deductibles, co-payment and claim conditions for this bill: "
        + bill_text
    )

    clauses = retrieve_policy(
        query,
        policy_id
    )

    if not clauses:
        return {
            "error": "No relevant policy clauses found."
        }

    report = analyze_claim(
        bill_text,
        "\n".join(clauses)
    )

    return {
        "policy_id": policy_id,
        "relevant_clauses": clauses,
        "claim_assessment": report
    }


# TOOL 3: Calculate estimated claim
def calculate_claim_amount(
    eligible_amount: float,
    deductible: float = 0,
    copay_percentage: float = 0,
    sublimit: float = None
) -> dict:
    """Calculate estimated payable amount using supplied verified policy values."""

    return calculate_claim(
        eligible_amount,
        deductible,
        copay_percentage,
        sublimit
    )


# ROOT ADK AGENT
root_agent = Agent(
    name="medirecover_agent",

    model="gemini-3.5-flash-lite",

    description="AI-powered medical insurance claim recovery agent.",

    instruction="""
    You are MEDIRECOVER AI, an insurance claim analysis agent.

    You have three tools:

    1. index_policy:
       Reads and indexes insurance policy PDFs.

    2. assess_claim:
       Reads hospital bills, retrieves relevant policy clauses
       through RAG, and analyses the claim using Gemini.

    3. calculate_claim_amount:
       Calculates estimated insurer payable amounts using
       verified financial values and policy rules.

    WORKFLOW:

    - First, index the insurance policy if it has not been indexed.
    - Next, assess the hospital bill against the correct policy ID.
    - Explain covered expenses, exclusions, limits and missing details.
    - Use the calculator only when eligible amount, deductible,
      co-payment and applicable sublimit are supported by verified
      policy information.
    - Never invent missing financial values.
    - Never guarantee claim approval.
    - Clearly label results as preliminary assessments.
    - Human verification is required.
    """,

    tools=[
        index_policy,
        assess_claim,
        calculate_claim_amount
    ]
)