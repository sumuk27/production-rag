"""
src/rag/generation/answerer.py — Generate answers from retrieved chunks using an LLM.

WHAT HAPPENS IN THIS STEP?
----------------------------
After retrieval, we have the top-K most relevant text chunks. This module:
  1. Formats those chunks into a structured "context" block.
  2. Builds a prompt that instructs the LLM to answer ONLY from the context.
  3. Calls the Gemini API with that prompt.
  4. Parses the response.
  5. Attaches source citations to the answer.

WHY "ANSWER ONLY FROM CONTEXT"?
---------------------------------
This is the key safety property of RAG. By instructing the LLM to only
use the provided context:
  - The answer is grounded in YOUR documents (not the LLM's training data)
  - You can verify claims by checking the cited sources
  - The LLM says "I don't have enough information" instead of hallucinating

PROMPT ENGINEERING:
--------------------
Prompt engineering is the art of writing instructions that guide an LLM
to produce the behavior you want. Our prompt:
  1. Sets the ROLE: "You are a helpful research assistant..."
  2. Provides CONTEXT: the retrieved chunks, labeled with sources
  3. States CONSTRAINTS: "Only use the provided context. Do not use prior knowledge."
  4. Asks the QUESTION
  5. Specifies OUTPUT FORMAT: include citations

CITATIONS:
----------
Each chunk carries metadata: source filename and page number. We include
this in the context block so the LLM can reference it in the answer:
  "According to [ml_textbook.pdf, page 3], gradient descent is..."

HALLUCINATION HANDLING:
------------------------
If the retrieved chunks don't contain enough information to answer the
question, the LLM should say so rather than making something up. Our
prompt explicitly instructs it to say "I don't have enough information
in the provided documents."
"""

from dataclasses import dataclass, field
from pathlib import Path

import google.generativeai as genai
from loguru import logger

from rag.config import settings


# ---------------------------------------------------------------------------
# RESPONSE DATA CLASS
# ---------------------------------------------------------------------------
@dataclass
class RAGResponse:
    """
    The structured output of the RAG system for one question.

    Attributes:
        question:    The original user question.
        answer:      The LLM-generated answer text.
        sources:     List of source citations (filename + page number).
        chunks_used: The raw retrieved chunks used to generate the answer.
        model:       The LLM model identifier that generated the answer.
    """

    question: str
    answer: str
    sources: list[dict] = field(default_factory=list)
    chunks_used: list[dict] = field(default_factory=list)
    model: str = ""

    def format_with_sources(self) -> str:
        """
        Return a formatted string combining the answer and source list.
        Useful for terminal output or simple display.
        """
        output = [f"**Answer:**\n{self.answer}"]

        if self.sources:
            output.append("\n**Sources:**")
            for i, src in enumerate(self.sources, 1):
                source_str = src.get("source", "Unknown")
                page = src.get("page")
                if page:
                    source_str += f", page {page}"
                output.append(f"  [{i}] {source_str}")

        return "\n".join(output)


# ---------------------------------------------------------------------------
# RAG ANSWERER CLASS
# ---------------------------------------------------------------------------
class RAGAnswerer:
    """
    Combines retrieved chunks with an LLM to produce cited answers.

    Usage:
        answerer = RAGAnswerer()
        response = answerer.answer(
            question="What is gradient descent?",
            retrieved_chunks=retriever.retrieve("What is gradient descent?")
        )
        print(response.format_with_sources())
    """

    def __init__(
        self,
        model_name: str | None = None,
        prompt_template_path: str | Path | None = None,
    ) -> None:
        """
        Configure the Gemini client and load the prompt template.

        Args:
            model_name:           Gemini model ID. Defaults to settings.gemini_model_name.
            prompt_template_path: Path to the prompt template .txt file.
                                  Defaults to prompts/qa_prompt.txt.
        """
        self.model_name = model_name or settings.gemini_model_name

        # Configure the Gemini SDK with our API key.
        # genai.configure() sets the key globally for all subsequent API calls.
        if not settings.google_api_key:
            raise ValueError(
                "GOOGLE_API_KEY is not set. "
                "Add it to your .env file:\n  GOOGLE_API_KEY=your_key_here"
            )

        genai.configure(api_key=settings.google_api_key)

        # Create a GenerativeModel instance.
        # This does NOT make an API call — it just sets up the client.
        self._model = genai.GenerativeModel(self.model_name)

        # Load the prompt template
        template_path = Path(
            prompt_template_path
            or settings.prompts_dir / "qa_prompt.txt"
        )
        self._prompt_template = self._load_prompt_template(template_path)

        logger.success(f"RAGAnswerer ready (model: {self.model_name})")

    # ------------------------------------------------------------------
    # PUBLIC: answer
    # ------------------------------------------------------------------
    def answer(
        self,
        question: str,
        retrieved_chunks: list[dict],
        temperature: float = 0.1,
    ) -> RAGResponse:
        """
        Generate an answer for a question using retrieved chunks as context.

        Args:
            question:         The user's question.
            retrieved_chunks: Output of SemanticRetriever.retrieve() — list of
                              dicts with "text", "metadata", "similarity" keys.
            temperature:      LLM sampling temperature (0.0 = deterministic,
                              1.0 = creative/random). Low temperature (0.1) is
                              best for factual Q&A to reduce hallucinations.

        Returns:
            A RAGResponse object with the answer, sources, and used chunks.
        """
        question = question.strip()
        if not question:
            raise ValueError("Question cannot be empty.")

        if not retrieved_chunks:
            logger.warning("No chunks provided — returning insufficient evidence response")
            return RAGResponse(
                question=question,
                answer=(
                    "I don't have enough information in the provided documents "
                    "to answer this question."
                ),
                sources=[],
                chunks_used=[],
                model=self.model_name,
            )

        logger.info(f"Generating answer for: {question[:80]!r}...")

        # Step 1: Format the retrieved chunks into a context block
        context_block = self._format_context(retrieved_chunks)

        # Step 2: Build the full prompt
        prompt = self._build_prompt(question, context_block)

        logger.debug(f"  Prompt length: {len(prompt)} characters")
        logger.debug(f"  Context from {len(retrieved_chunks)} chunks")

        # Step 3: Call the Gemini API
        answer_text = self._call_llm(prompt, temperature)

        # Step 4: Extract unique source citations from the used chunks
        sources = self._extract_sources(retrieved_chunks)

        logger.success(f"Answer generated ({len(answer_text)} characters)")

        return RAGResponse(
            question=question,
            answer=answer_text,
            sources=sources,
            chunks_used=retrieved_chunks,
            model=self.model_name,
        )

    # ------------------------------------------------------------------
    # PRIVATE: _format_context
    # ------------------------------------------------------------------
    def _format_context(self, chunks: list[dict]) -> str:
        """
        Format retrieved chunks into a labeled context block for the prompt.

        Each chunk is labeled with its source so the LLM can cite it.

        Example output:
            [Source 1: machine_learning.pdf, page 5]
            Gradient descent is an optimization algorithm...

            [Source 2: deep_learning_intro.pdf, page 12]
            In neural networks, gradient descent updates weights...

        Args:
            chunks: Retrieved chunks from SemanticRetriever.

        Returns:
            A multi-line string context block.
        """
        lines: list[str] = []

        for i, chunk in enumerate(chunks, 1):
            metadata = chunk.get("metadata", {})
            source = metadata.get("source", "Unknown source")
            page = metadata.get("page")

            # Build the source label
            if page:
                label = f"[Source {i}: {source}, page {page}]"
            else:
                label = f"[Source {i}: {source}]"

            similarity = chunk.get("similarity", 0.0)

            lines.append(f"{label}  (relevance: {similarity:.2%})")
            lines.append(chunk.get("text", ""))
            lines.append("")  # blank line between chunks

        return "\n".join(lines).strip()

    # ------------------------------------------------------------------
    # PRIVATE: _build_prompt
    # ------------------------------------------------------------------
    def _build_prompt(self, question: str, context_block: str) -> str:
        """
        Fill the prompt template with the question and context.

        The template uses {question} and {context} as placeholders.

        Args:
            question:      The user's question.
            context_block: The formatted chunk context from _format_context().

        Returns:
            The complete prompt string ready to send to the LLM.
        """
        return self._prompt_template.format(
            question=question,
            context=context_block,
        )

    # ------------------------------------------------------------------
    # PRIVATE: _call_llm
    # ------------------------------------------------------------------
    def _call_llm(self, prompt: str, temperature: float) -> str:
        """
        Send the prompt to Gemini and return the text response.

        Args:
            prompt:      The complete prompt string.
            temperature: Sampling temperature (0.0 – 1.0).

        Returns:
            The LLM's response text.

        Raises:
            google.api_core.exceptions.GoogleAPIError: On API failures.
        """
        try:
            response = self._model.generate_content(
                prompt,
                generation_config=genai.GenerationConfig(
                    temperature=temperature,
                    # max_output_tokens: cap the answer length.
                    # 1024 tokens ≈ 750 words — generous for most answers.
                    max_output_tokens=1024,
                    # top_p (nucleus sampling): consider tokens making up top 95%
                    # of probability mass. Combined with low temperature, this
                    # produces focused, factual answers.
                    top_p=0.95,
                ),
            )

            # Extract the text from the response object.
            # response.text is the full generated text as a plain string.
            answer = response.text

            if not answer or not answer.strip():
                return "The model returned an empty response. Please try again."

            return answer.strip()

        except Exception as e:
            logger.error(f"LLM API call failed: {e}")
            return f"Error generating answer: {e}"

    # ------------------------------------------------------------------
    # PRIVATE: _extract_sources
    # ------------------------------------------------------------------
    def _extract_sources(self, chunks: list[dict]) -> list[dict]:
        """
        Extract unique source citations from the retrieved chunks.

        Deduplicates by (source filename, page) pair so we don't list
        the same page twice if multiple chunks came from it.

        Args:
            chunks: The retrieved chunks.

        Returns:
            List of unique source dicts, e.g.:
            [{"source": "ml.pdf", "page": 3}, {"source": "ml.pdf", "page": 5}]
        """
        seen: set[tuple] = set()
        sources: list[dict] = []

        for chunk in chunks:
            metadata = chunk.get("metadata", {})
            source = metadata.get("source", "Unknown")
            page = metadata.get("page")

            key = (source, page)
            if key not in seen:
                seen.add(key)
                citation: dict = {"source": source}
                if page:
                    citation["page"] = page
                sources.append(citation)

        return sources

    # ------------------------------------------------------------------
    # PRIVATE: _load_prompt_template
    # ------------------------------------------------------------------
    @staticmethod
    def _load_prompt_template(path: Path) -> str:
        """
        Load the prompt template from a text file.

        Falls back to a built-in default template if the file doesn't exist.
        """
        if path.exists():
            template = path.read_text(encoding="utf-8")
            logger.debug(f"Loaded prompt template from {path}")
            return template

        # Built-in fallback template — used if prompts/qa_prompt.txt is missing
        logger.warning(f"Prompt template not found at {path} — using built-in default")
        return _DEFAULT_PROMPT_TEMPLATE


# ---------------------------------------------------------------------------
# DEFAULT PROMPT TEMPLATE
# ---------------------------------------------------------------------------
# This is stored here as a fallback. The primary template is in prompts/qa_prompt.txt.
# {question} and {context} are Python .format() placeholders.
_DEFAULT_PROMPT_TEMPLATE = """\
You are a precise and helpful research assistant. Your task is to answer questions \
based EXCLUSIVELY on the provided context excerpts from source documents.

RULES:
1. Only use information explicitly stated in the context below.
2. Do NOT use your general training knowledge.
3. If the context does not contain enough information to answer the question, \
say exactly: "I don't have enough information in the provided documents to answer this question."
4. Always cite the source when you use information from it, using the format [Source N].
5. Be concise and accurate.

---
CONTEXT:
{context}
---

QUESTION: {question}

ANSWER:
"""
