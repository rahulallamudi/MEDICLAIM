import os
import time

from dotenv import load_dotenv
from google import genai
from google.genai import types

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


def create_embeddings(
    texts,
    task_type="RETRIEVAL_DOCUMENT"
):
    if not texts:
        return []

    client = _get_client()
    all_embeddings = []

    # Process only 4 chunks per request
    batch_size = 4

    for i in range(0, len(texts), batch_size):

        batch = texts[i:i + batch_size]

        for attempt in range(4):
            try:
                response = client.models.embed_content(
                    model="gemini-embedding-001",
                    contents=batch,
                    config=types.EmbedContentConfig(
                        task_type=task_type,
                        output_dimensionality=768
                    )
                )

                all_embeddings.extend([
                    embedding.values
                    for embedding in response.embeddings
                ])

                break

            except Exception as error:
                if "429" in str(error) and attempt < 3:
                    wait_time = 10 * (2 ** attempt)
                    print(
                        f"Embedding quota reached. "
                        f"Waiting {wait_time} seconds..."
                    )
                    time.sleep(wait_time)
                else:
                    raise

        # Pause between batches
        if i + batch_size < len(texts):
            time.sleep(8)

    return all_embeddings