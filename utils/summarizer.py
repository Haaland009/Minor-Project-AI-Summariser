"""
summarizer.py
=============
NLP summarization engine with two approaches:

1. **Extractive (TextRank):** Uses spaCy for sentence tokenization and
   NetworkX's PageRank algorithm to rank and select the most important
   sentences from the original text.

2. **Abstractive (BART/DistilBART):** Uses a pre-trained Hugging Face
   transformer model to generate new, human-like summary text.

Both approaches support three summary types: brief, detailed, and bullet.
"""

import logging

import spacy
import networkx as nx
import numpy as np

from transformers import pipeline

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Lazy-loaded globals (loaded once on first use to save startup time)
# ---------------------------------------------------------------------------
_nlp = None
_abstractive_pipeline = None


def _get_spacy_model():
    """Load the spaCy English model (lazy singleton)."""
    global _nlp
    if _nlp is None:
        logger.info("Loading spaCy model 'en_core_web_sm'...")
        _nlp = spacy.load("en_core_web_sm")
    return _nlp


def _get_abstractive_pipeline():
    """Load the Hugging Face summarization pipeline (lazy singleton)."""
    global _abstractive_pipeline
    if _abstractive_pipeline is None:
        model_name = "sshleifer/distilbart-cnn-12-6"
        logger.info(f"Loading Hugging Face model '{model_name}'...")
        _abstractive_pipeline = pipeline(
            "summarization",
            model=model_name,
            tokenizer=model_name,
        )
    return _abstractive_pipeline


# ---------------------------------------------------------------------------
# Summary-type configuration
# ---------------------------------------------------------------------------
SUMMARY_CONFIG = {
    "brief": {
        "extractive_sentences": 3,
        "abstractive_max_length": 80,
        "abstractive_min_length": 25,
    },
    "detailed": {
        "extractive_sentences": 7,
        "abstractive_max_length": 200,
        "abstractive_min_length": 80,
    },
    "bullet": {
        "extractive_sentences": 5,
        "abstractive_max_length": 150,
        "abstractive_min_length": 50,
    },
}


# ---------------------------------------------------------------------------
# Extractive Summarization (TextRank)
# ---------------------------------------------------------------------------
def _build_similarity_matrix(sentences, nlp):
    """
    Build a cosine-similarity matrix between sentence vectors.
    Used by the TextRank algorithm to weight the sentence graph.
    """
    # Convert sentences to document vectors via spaCy
    sent_vectors = []
    for sent in sentences:
        doc = nlp(sent)
        if doc.vector_norm:
            sent_vectors.append(doc.vector)
        else:
            sent_vectors.append(np.zeros(doc.vector.shape))

    n = len(sent_vectors)
    similarity_matrix = np.zeros((n, n))

    for i in range(n):
        for j in range(n):
            if i != j:
                vi = sent_vectors[i]
                vj = sent_vectors[j]
                norm_i = np.linalg.norm(vi)
                norm_j = np.linalg.norm(vj)
                if norm_i and norm_j:
                    similarity_matrix[i][j] = np.dot(vi, vj) / (norm_i * norm_j)

    return similarity_matrix


def extractive_summary(text: str, num_sentences: int = 5) -> str:
    """
    Generate an extractive summary using the TextRank algorithm.

    Steps:
        1. Tokenize text into sentences using spaCy.
        2. Build a similarity matrix between sentence vectors.
        3. Construct a graph and apply PageRank to rank sentences.
        4. Select the top-N sentences in their original order.

    Args:
        text:          Input text to summarize.
        num_sentences: Number of sentences to include in the summary.

    Returns:
        A summary string composed of the most important sentences.
    """
    nlp = _get_spacy_model()
    doc = nlp(text[:100000])  # Limit input to avoid memory issues

    # Extract sentences (filter out very short ones)
    sentences = [
        sent.text.strip()
        for sent in doc.sents
        if len(sent.text.strip()) > 10
    ]

    if len(sentences) <= num_sentences:
        return " ".join(sentences)

    # Build similarity matrix and create graph
    sim_matrix = _build_similarity_matrix(sentences, nlp)
    graph = nx.from_numpy_array(sim_matrix)

    # Apply PageRank to get sentence importance scores
    try:
        scores = nx.pagerank(graph, max_iter=100)
    except nx.PowerIterationFailedConvergence:
        # Fallback: return the first N sentences if PageRank doesn't converge
        logger.warning("PageRank did not converge; using first N sentences.")
        return " ".join(sentences[:num_sentences])

    # Rank sentences by score, then reorder by original position
    ranked = sorted(
        ((scores[i], i) for i in range(len(sentences))),
        key=lambda x: x[0],
        reverse=True,
    )
    top_indices = sorted([idx for _, idx in ranked[:num_sentences]])
    summary_sentences = [sentences[i] for i in top_indices]

    return " ".join(summary_sentences)


# ---------------------------------------------------------------------------
# Abstractive Summarization (Hugging Face BART / DistilBART)
# ---------------------------------------------------------------------------
# The BART tokenizer has a maximum input length of 1024 tokens.
# For longer documents we chunk the text and summarize each chunk.
MAX_CHUNK_TOKENS = 1024
OVERLAP_TOKENS = 50


def _chunk_text(text: str, max_tokens: int = MAX_CHUNK_TOKENS) -> list[str]:
    """
    Split text into chunks that fit within the model's token limit.

    Uses a simple word-based approximation (1 token ≈ 0.75 words)
    with overlap to preserve context across chunk boundaries.
    """
    words = text.split()
    # Approximate words-per-chunk (conservative: ~0.75 words per token)
    max_words = int(max_tokens * 0.75)
    overlap_words = int(OVERLAP_TOKENS * 0.75)

    chunks = []
    start = 0

    while start < len(words):
        end = start + max_words
        chunk = " ".join(words[start:end])
        chunks.append(chunk)
        start = end - overlap_words  # overlap for continuity

    return chunks


def abstractive_summary(
    text: str,
    max_length: int = 150,
    min_length: int = 40,
) -> str:
    """
    Generate an abstractive summary using a pre-trained BART model.

    For texts exceeding the model's token limit (1024 tokens), the text
    is split into overlapping chunks. Each chunk is summarized independently,
    then the chunk summaries are combined and (if long enough) re-summarized
    into a final coherent summary.

    Args:
        text:       Input text to summarize.
        max_length: Maximum number of tokens in the output summary.
        min_length: Minimum number of tokens in the output summary.

    Returns:
        A generated summary string.
    """
    summarizer = _get_abstractive_pipeline()

    # Check if text is short enough for a single pass
    word_count = len(text.split())

    if word_count <= int(MAX_CHUNK_TOKENS * 0.75):
        # Single-pass summarization
        result = summarizer(
            text,
            max_length=max_length,
            min_length=min_length,
            do_sample=False,
            truncation=True,
        )
        return result[0]["summary_text"]

    # --- Chunked summarization for long documents ---
    logger.info(f"Document has ~{word_count} words; using chunked summarization.")
    chunks = _chunk_text(text)
    chunk_summaries = []

    for i, chunk in enumerate(chunks):
        logger.info(f"  Summarizing chunk {i + 1}/{len(chunks)}...")
        try:
            result = summarizer(
                chunk,
                max_length=max_length,
                min_length=min(min_length, 20),
                do_sample=False,
                truncation=True,
            )
            chunk_summaries.append(result[0]["summary_text"])
        except Exception as e:
            logger.warning(f"  Chunk {i + 1} failed: {e}")
            continue

    if not chunk_summaries:
        raise ValueError("Abstractive summarization failed on all text chunks.")

    combined = " ".join(chunk_summaries)

    # If the combined chunk summaries are still long, do a final pass
    if len(combined.split()) > int(MAX_CHUNK_TOKENS * 0.75):
        try:
            result = summarizer(
                combined,
                max_length=max_length,
                min_length=min_length,
                do_sample=False,
                truncation=True,
            )
            return result[0]["summary_text"]
        except Exception:
            return combined
    elif len(combined.split()) > max_length:
        try:
            result = summarizer(
                combined,
                max_length=max_length,
                min_length=min_length,
                do_sample=False,
                truncation=True,
            )
            return result[0]["summary_text"]
        except Exception:
            return combined

    return combined


# ---------------------------------------------------------------------------
# Unified Entry Point
# ---------------------------------------------------------------------------
def _format_as_bullets(text: str) -> str:
    """Convert a block of text into bullet-point format."""
    nlp = _get_spacy_model()
    doc = nlp(text)
    sentences = [sent.text.strip() for sent in doc.sents if len(sent.text.strip()) > 10]
    return "\n".join(f"• {s}" for s in sentences)


def generate_summary(
    text: str,
    method: str = "extractive",
    summary_type: str = "brief",
) -> dict:
    """
    Unified summarization entry point.

    Args:
        text:         The document text to summarize.
        method:       'extractive' or 'abstractive'.
        summary_type: 'brief', 'detailed', or 'bullet'.

    Returns:
        A dict containing:
            - summary:             The generated summary text.
            - method:              The method used.
            - summary_type:        The type of summary generated.
            - original_word_count: Word count of the input text.
            - summary_word_count:  Word count of the summary.
    """
    if not text or len(text.strip()) < 30:
        raise ValueError("Input text is too short to summarize (< 30 characters).")

    config = SUMMARY_CONFIG.get(summary_type, SUMMARY_CONFIG["brief"])
    original_word_count = len(text.split())

    if method == "extractive":
        summary = extractive_summary(
            text,
            num_sentences=config["extractive_sentences"],
        )
    elif method == "abstractive":
        summary = abstractive_summary(
            text,
            max_length=config["abstractive_max_length"],
            min_length=config["abstractive_min_length"],
        )
    else:
        raise ValueError(f"Unknown summarization method: '{method}'")

    # Format as bullet points if requested
    if summary_type == "bullet":
        summary = _format_as_bullets(summary)

    return {
        "summary": summary,
        "method": method,
        "summary_type": summary_type,
        "original_word_count": original_word_count,
        "summary_word_count": len(summary.split()),
    }
