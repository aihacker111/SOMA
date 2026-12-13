"""Scientific Environments, Real Open Datasets, Mini-Mathlib Prover & Executable Sandbox."""

from .datasets import (
    DATASET_URLS,
    LANG_MATH_DATASETS,
    LANGUAGE_DATASETS,
    MATH_DATASETS,
    RealDatasetHub,
    download_real_datasets,
    render_text_structure_32,
)
from .pretrain_corpus import LANG_MATH_CORPUS_SOURCES, LANGUAGE_ONLY_CORPUS_SOURCES, prepare_pretraining_corpus
from .proof_guide import (
    ProofDiagnosis,
    are_mathematically_equivalent,
    generate_isomorphic_perturbation,
    proof_backend_name,
    verify_first_principles,
)
from .prover import MINI_MATHLIB_THEOREMS, LeanTheoremTask, render_goal_graph_32, verify_lean_tactic
from .sandbox import SymbolicLibrary, VerificationResult, safe_eval_expression, verify_in_sandbox
from .universe import ScientificSample, ScientificUniverse

__all__ = [
    "DATASET_URLS",
    "LANG_MATH_CORPUS_SOURCES",
    "LANGUAGE_ONLY_CORPUS_SOURCES",
    "LANG_MATH_DATASETS",
    "LANGUAGE_DATASETS",
    "MATH_DATASETS",
    "LeanTheoremTask",
    "MINI_MATHLIB_THEOREMS",
    "ProofDiagnosis",
    "RealDatasetHub",
    "ScientificSample",
    "ScientificUniverse",
    "SymbolicLibrary",
    "VerificationResult",
    "are_mathematically_equivalent",
    "download_real_datasets",
    "generate_isomorphic_perturbation",
    "prepare_pretraining_corpus",
    "proof_backend_name",
    "render_goal_graph_32",
    "render_text_structure_32",
    "safe_eval_expression",
    "verify_first_principles",
    "verify_in_sandbox",
    "verify_lean_tactic",
]
