from __future__ import annotations

import math
import os
import re
from typing import Optional, Tuple, Union

import gensim.downloader as api
import nltk
import numpy as np
import torch
from gensim.models import Word2Vec
from nltk.tokenize import word_tokenize
from sacremoses import MosesDetokenizer
from torch import Tensor

from pii_benchmark.anonymizers.anonymizer import Anonymizer


DEFAULT_EPSILON = 11.0
DEFAULT_BETA = 0.001
DEFAULT_MODEL_NAME = "glove-wiki-gigaword-50"

HTML_CLEANER = re.compile(r"<.*?>")


def _ensure_nltk_tokenizers() -> None:
    """Ensure the tokenizers required by current and older NLTK releases exist."""
    resources = (
        ("tokenizers/punkt", "punkt"),
        ("tokenizers/punkt_tab", "punkt_tab"),
    )

    for lookup_path, download_name in resources:
        try:
            nltk.data.find(lookup_path)
        except LookupError:
            nltk.download(download_name, quiet=True)


def _seed_random_generators(seed: Optional[int]) -> None:
    if seed is None:
        return

    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    if (
        hasattr(torch, "mps")
        and hasattr(torch.mps, "manual_seed")
    ):
        try:
            torch.mps.manual_seed(seed)
        except RuntimeError:
            pass


def _mps_is_available() -> bool:
    return bool(
        hasattr(torch.backends, "mps")
        and torch.backends.mps.is_built()
        and torch.backends.mps.is_available()
    )


def _smoke_test_device(device: torch.device) -> None:
    """
    Exercise the tensor operations used by TEM before moving the full embedding
    matrix to an accelerator. This allows automatic fallback to CPU when a
    backend is present but does not support a required operation.
    """
    vectors = torch.tensor(
        [[0.0, 0.0], [1.0, 1.0]],
        dtype=torch.float32,
        device=device,
    )
    target = vectors[0, None]
    distances = torch.linalg.vector_norm(
        vectors - target,
        dim=-1,
    )
    ids = (
        distances < 2.0
    ).nonzero(as_tuple=False)[:, 0]
    scores = torch.hstack(
        [
            -distances[ids],
            torch.tensor(
                [-1.0],
                dtype=distances.dtype,
                device=device,
            ),
        ]
    )
    _ = int(torch.argmax(scores).item())


def resolve_device(
    device: Optional[Union[str, torch.device]] = None,
) -> torch.device:
    """
    Select one device for Windows, macOS, or CPU-only systems.

    Priority in automatic mode:
      1. CUDA, normally Windows/Linux with a supported NVIDIA GPU.
      2. MPS, normally Apple Silicon macOS.
      3. CPU, including Intel Macs and Windows systems without CUDA.

    An explicit device argument, or the TEM_DEVICE environment variable,
    overrides automatic selection.
    """
    requested = device

    if requested is None:
        environment_device = os.environ.get(
            "TEM_DEVICE",
            "",
        ).strip()
        requested = environment_device or None

    if requested is not None:
        selected = torch.device(requested)

        if (
            selected.type == "cuda"
            and not torch.cuda.is_available()
        ):
            raise RuntimeError(
                "TEM device 'cuda' was requested, but CUDA is unavailable."
            )

        if (
            selected.type == "mps"
            and not _mps_is_available()
        ):
            raise RuntimeError(
                "TEM device 'mps' was requested, but MPS is unavailable."
            )

        _smoke_test_device(selected)
        return selected

    candidates = []

    if torch.cuda.is_available():
        candidates.append(torch.device("cuda"))

    if _mps_is_available():
        candidates.append(torch.device("mps"))

    candidates.append(torch.device("cpu"))

    for candidate in candidates:
        try:
            _smoke_test_device(candidate)
            return candidate
        except (RuntimeError, NotImplementedError) as exc:
            print(
                "TEM device",
                candidate,
                "failed its operation check and will be skipped:",
                exc,
            )

    raise RuntimeError("TEM could not initialize a supported PyTorch device.")


def get_threshold(
    beta: float,
    epsilon: float,
    model: Word2Vec,
) -> float:
    """
    Calculate the RAT-BENCH TEM truncation threshold:

        gamma = (2 / epsilon) *
                log(((1 - beta) / beta) * (|V| - 1))
    """
    if epsilon <= 0:
        raise ValueError("epsilon must be greater than zero.")

    if not 0 < beta < 1:
        raise ValueError("beta must lie strictly between zero and one.")

    vocab_size = len(model.vectors)

    if vocab_size < 2:
        raise ValueError("The embedding vocabulary must contain at least two words.")

    x = ((1 - beta) / beta) * (vocab_size - 1)
    return float((2 / epsilon) * np.log(x))


def radius_neighbors(
    vectors: Tensor,
    vector: Tensor,
    radius: float,
) -> Tuple[Tensor, Tensor]:
    distances = torch.linalg.vector_norm(
        vectors - vector,
        dim=-1,
    )
    in_radius = distances < radius
    selected_distances = distances[in_radius]
    selected_ids = in_radius.nonzero(
        as_tuple=False
    )[:, 0]
    return selected_distances, selected_ids


def truncated_exponential_mechanism(
    word: str,
    model: Word2Vec,
    cuda_vectors: Tensor,
    gumbel_sampler: torch.distributions.Gumbel,
    gamma: float,
    epsilon: float,
) -> str:
    """
    Apply the same TEM word mechanism as RAT-BENCH.

    The legacy parameter name ``cuda_vectors`` is retained for compatibility,
    but the tensor may live on CUDA, MPS, or CPU.
    """
    device = cuda_vectors.device

    vector = cuda_vectors[
        model.key_to_index[word],
        None,
    ]

    distances, ids = radius_neighbors(
        cuda_vectors,
        vector,
        gamma,
    )

    if distances.numel() == 0:
        raise RuntimeError(
            "TEM found no in-threshold candidates, including the source word."
        )

    vocab_size = len(model.vectors)
    out_of_threshold_count = (
        vocab_size - int(distances.numel())
    )

    scores = -distances

    if out_of_threshold_count > 0:
        perpendicular_score_value = (
            -gamma
            + 2
            * math.log(out_of_threshold_count)
            / epsilon
        )
        perpendicular_score = torch.tensor(
            [perpendicular_score_value],
            dtype=distances.dtype,
            device=device,
        )
        scores = torch.hstack(
            [
                scores,
                perpendicular_score,
            ]
        )

    # Sampling on CPU is deliberate. It preserves the same Gumbel distribution
    # while avoiding backend-specific random-distribution limitations on MPS.
    noises = gumbel_sampler.sample(
        (int(scores.numel()),)
    )[:, 0].to(
        device=device,
        dtype=scores.dtype,
    )

    if noises.shape != scores.shape:
        raise RuntimeError(
            "TEM Gumbel noise shape does not match the score vector."
        )

    selected_index = int(
        torch.argmax(
            scores + noises
        ).item()
    )

    outside_bucket_selected = (
        out_of_threshold_count > 0
        and selected_index
        == int(distances.numel())
    )

    if outside_bucket_selected:
        support = np.setdiff1d(
            np.arange(vocab_size),
            ids.detach().cpu().numpy(),
            assume_unique=False,
        )

        if len(support) != out_of_threshold_count:
            raise RuntimeError(
                "TEM outside-threshold support size is inconsistent."
            )

        private_word_id = int(
            np.random.choice(support)
        )
    else:
        private_word_id = int(
            ids[selected_index].item()
        )

    return model.index_to_key[
        private_word_id
    ]


def tem_review(
    review: str,
    model: Word2Vec,
    cuda_vectors: Tensor,
    gumbel_sampler: torch.distributions.Gumbel,
    gamma: float,
    html_cleaner: re.Pattern,
    epsilon: float,
) -> str:
    """
    Apply TEM to a text.

    This preserves the original RAT-BENCH out-of-vocabulary behavior:
    tokens absent from the embedding vocabulary are dropped.
    """
    _ensure_nltk_tokenizers()

    try:
        tokens = word_tokenize(
            re.sub(
                html_cleaner,
                "",
                review.lower(),
            )
        )
    except LookupError:
        _ensure_nltk_tokenizers()
        tokens = word_tokenize(
            re.sub(
                html_cleaner,
                "",
                review.lower(),
            )
        )

    private_words = []

    for word in tokens:
        if word in model.key_to_index:
            private_words.append(
                truncated_exponential_mechanism(
                    word=word,
                    model=model,
                    cuda_vectors=cuda_vectors,
                    gumbel_sampler=gumbel_sampler,
                    gamma=gamma,
                    epsilon=epsilon,
                )
            )

    return MosesDetokenizer().detokenize(
        private_words,
        return_str=True,
    )


class TEMAnonymizer(Anonymizer):
    def __init__(
        self,
        epsilon: float = DEFAULT_EPSILON,
        beta: float = DEFAULT_BETA,
        model_name: str = DEFAULT_MODEL_NAME,
        num_trees: int = 500,
        device: Optional[
            Union[str, torch.device]
        ] = None,
        seed: Optional[int] = None,
    ) -> None:
        super().__init__()

        del num_trees

        if epsilon <= 0:
            raise ValueError("epsilon must be greater than zero.")

        if not 0 < beta < 1:
            raise ValueError("beta must lie strictly between zero and one.")

        _seed_random_generators(seed)

        self.epsilon = float(epsilon)
        self.beta = float(beta)
        self.model_name = model_name
        self.seed = seed

        self.device = resolve_device(device)
        self.model = api.load(model_name)
        self.gamma = get_threshold(
            beta=self.beta,
            epsilon=self.epsilon,
            model=self.model,
        )

        # Keep the Gumbel sampler on CPU for CUDA/MPS portability.
        mean = torch.tensor(
            [0.0],
            dtype=torch.float32,
        )
        scale = torch.tensor(
            [2 / self.epsilon],
            dtype=torch.float32,
        )
        self.gumbel_sampler = (
            torch.distributions.Gumbel(
                mean,
                scale,
            )
        )

        self.cuda_vectors = torch.from_numpy(
            np.asarray(
                self.model.vectors,
                dtype=np.float32,
            )
        ).to(self.device)

        print(
            "TEMAnonymizer model:",
            self.model_name,
        )
        print(
            "TEMAnonymizer epsilon:",
            self.epsilon,
        )
        print(
            "TEMAnonymizer beta:",
            self.beta,
        )
        print(
            "TEMAnonymizer device:",
            self.device,
        )
        # print(
        #     "OOV behavior: original RAT-BENCH style, "
        #     "OOV tokens are dropped."
        # )

    def anonymize(
        self,
        text: str,
        *args,
        **kwargs,
    ) -> str:
        del args, kwargs

        return tem_review(
            review=text,
            model=self.model,
            cuda_vectors=self.cuda_vectors,
            gumbel_sampler=self.gumbel_sampler,
            gamma=self.gamma,
            html_cleaner=HTML_CLEANER,
            epsilon=self.epsilon,
        )
