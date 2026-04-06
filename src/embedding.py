"""
embedding.py
=======================================================================
Exact implementation of the method from the paper:
"Unsupervised Text Segmentation via Kernel Change-Point Detection on Sentence Embeddings"
arXiv:2601.18788 (Sections 3 & 5)

This code follows the paper exactly:
- Sentence-level chunking (no overlap)
- Normalized embeddings Y_t
- Exact empirical cost Cb(s,e)
- Penalized objective L(τ') optimized by PELT
"""


import importlib
import math
import os

import numpy as np
import ruptures as rpt
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import rbf_kernel


MODEL_PRESETS = {
    "sbert": {
        "label": "Embed-KCPD (sBERT)",
        "backend": "sentence_transformers",
        "model_id": "sentence-transformers/all-MiniLM-L6-v2",
    },
    "mpnet": {
        "label": "Embed-KCPD (MPNet)",
        "backend": "sentence_transformers",
        "model_id": "sentence-transformers/all-mpnet-base-v2",
    },
    "roberta": {
        "label": "Embed-KCPD (RoBERTa)",
        "backend": "sentence_transformers",
        "model_id": "sentence-transformers/all-distilroberta-v1",
    },
    "text-embedding-3-small": {
        "label": "Embed-KCPD (text-embedding-3-small)",
        "backend": "openai",
        "model_id": "text-embedding-3-small",
    },
}


DEFAULT_MODEL_NAMES = ["sbert", "mpnet", "text-embedding-3-small", "roberta"]


def resolve_model_spec(model_name: str) -> dict[str, str]:
    """Resolve a public model name or alias into the actual backend config."""
    normalized = model_name.strip()
    lookup_key = normalized.lower()

    alias_map = {
        "all-mpnet-base-v2": "mpnet",
        "sentence-transformers/all-mpnet-base-v2": "mpnet",
        "all-minilm-l6-v2": "sbert",
        "sentence-transformers/all-minilm-l6-v2": "sbert",
        "all-distilroberta-v1": "roberta",
        "sentence-transformers/all-distilroberta-v1": "roberta",
        "text-embedding-3-small": "text-embedding-3-small",
        "sbert": "sbert",
        "mpnet": "mpnet",
        "roberta": "roberta",
    }

    preset_key = alias_map.get(lookup_key)
    if preset_key is not None:
        return MODEL_PRESETS[preset_key].copy()

    return {
        "label": f"Embed-KCPD ({normalized})",
        "backend": "sentence_transformers",
        "model_id": normalized,
    }


class EmbedKCPD:
    """
    Embed-KCPD: Exact reproduction of the paper's method (arXiv:2601.18788)
    
    Features:
    - Sentence-level units (1 sentence = 1 chunk)
    - Normalized sentence embeddings
    - Kernel Cost Cb(s,e) exactly as defined in Section 3
    - PELT optimization with penalty β_T
    """

    def __init__(self, 
                 model_name: str = "all-mpnet-base-v2",
                 kernel: str = "cosine",
                 C: float = 0.088,
                 min_size: int = 2):
        self.model_spec = resolve_model_spec(model_name)
        self.model_name = self.model_spec["model_id"]
        self.model_label = self.model_spec["label"]
        self.kernel = kernel.lower()
        self.C = C
        self.min_size = min_size
        self.embedding_backend = self._resolve_embedding_backend()
        print(f"[EmbedKCPD] Initialized | Model: {self.model_label} | Kernel: {kernel} | C={C}")

    def _resolve_embedding_backend(self) -> str:
        if self.model_spec["backend"] == "openai":
            if not os.getenv("OPENAI_API_KEY"):
                raise RuntimeError(
                    "text-embedding-3-small requires OPENAI_API_KEY to be set in the environment."
                )
            openai_module = importlib.import_module("openai")
            self.client = openai_module.OpenAI()
            self.model = None
            return "openai"

        self.model = SentenceTransformer(self.model_name)
        self.client = None
        return "sentence_transformers"

    def _encode_with_openai(self, sentences: list[str]) -> np.ndarray:
        vectors = []
        batch_size = 128

        for start in range(0, len(sentences), batch_size):
            batch = sentences[start:start + batch_size]
            response = self.client.embeddings.create(
                model=self.model_name,
                input=batch,
            )
            vectors.extend(item.embedding for item in response.data)

        embeddings = np.asarray(vectors, dtype=np.float32)
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        norms = np.where(norms == 0, 1.0, norms)
        return embeddings / norms

    def preprocess_and_embed(self, sentences: list[str]):
        """Normalize sentence text and create embeddings without changing sentence indices."""
        sentences = [sentence.strip() for sentence in sentences]

        if self.embedding_backend == "openai":
            Y = self._encode_with_openai(sentences)
        else:
            Y = self.model.encode(
                sentences,
                normalize_embeddings=True,
                batch_size=32,
                show_progress_bar=False,
            )
        
        print(f"[INFO] Processed {len(sentences)} sentences → Y shape: {Y.shape}")
        return sentences, Y

    # ===================== Cb(s,e) - EXACT FORMULA FROM SECTION 3 =====================
    def _create_cost_function(self, Y: np.ndarray):
        """Exact Cb(s,e) cost function as defined in the paper"""
        class KernelCost(rpt.base.BaseCost):
            model = "kernel"                     # Required by ruptures

            def __init__(self, embeddings, kernel_type, min_size):
                self.Y = embeddings
                self.kernel_type = kernel_type
                self._gram = None
                self.min_size = min_size

            def fit(self, signal):
                """Required by BaseCost - we store the signal"""
                self.signal = signal
                if signal.ndim == 1:
                    signal = signal.reshape(-1, 1)
                self.Y = signal

                if self.kernel_type == "cosine":
                    self._gram = self.Y @ self.Y.T
                else:
                    self._gram = rbf_kernel(self.Y, gamma=1.0)
                return self

            def error(self, start: int, end: int) -> float:
                """Exact Cb(s,e) formula from the paper"""
                block = self.Y[start:end]
                n = len(block)
                if n <= 1:
                    return 0.0

                gram = self._gram[start:end, start:end]
                sum_diag = np.trace(gram)
                sum_all = np.sum(gram)
                return sum_diag - (sum_all / n)

        return KernelCost(Y, self.kernel, self.min_size)

    # ===================== MAIN SEGMENTATION =====================
    def segment(self, sentences: list[str]):
        """Main method: PELT + Cb cost + penalty β_T"""
        if not sentences:
            raise ValueError("No sentences were provided for segmentation.")

        sentences, Y = self.preprocess_and_embed(sentences)
        T = len(Y)

        if T == 0:
            raise ValueError("No valid sentences were extracted from the input text.")

        if T < 2:
            print("[WARN] Fewer than 2 sentences were found; returning a single segment.")
            return [0, T], sentences

        beta = self.C * math.sqrt(T * math.log(T))

        cost_func = self._create_cost_function(Y)

        algo = rpt.Pelt(custom_cost=cost_func, min_size=self.min_size, jump=1).fit(Y)
        change_points = algo.predict(pen=beta)

        print(f"\n{'='*70}")
        print("EMBED-KCPD SEGMENTATION RESULTS")
        print(f"{'='*70}")
        print(f"Number of change points: {len(change_points)-1}\n")

        for i in range(len(change_points)-1):
            start = change_points[i]
            end = change_points[i+1]
            preview = sentences[start][:70] + "..." if len(sentences[start]) > 70 else sentences[start]
            print(f"Segment {i+1:2d}: sentences {start+1:3d} → {end:3d} | {preview}")

        return change_points, sentences


# ===================== USAGE EXAMPLE =====================
if __name__ == "__main__":
    # Test text with clear topic changes
    sentences = [
        "dcm 44 cu",
        "sv 44 cu"
    ]

    kcpd = EmbedKCPD(
        model_name="all-mpnet-base-v2",
        kernel="cosine",
        C=0.05,
        min_size=2
    )

    change_points, sentences = kcpd.segment(sentences)