import re

def clean_narrative(text):
    """
    Workflow: Clean text for better embeddings.
    - Lowercase: Standardize casing.
    - Remove special chars: Reduce noise.
    - Remove boilerplate: Common phrases like "I am writing to...".
    Learning: Clean data leads to better semantic search.
    """
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r'[^a-z0-9\s]', '', text)  # Remove special chars
    text = re.sub(r'i am writing to file a complaint|please help', '', text)  # Boilerplate
    return text.strip()