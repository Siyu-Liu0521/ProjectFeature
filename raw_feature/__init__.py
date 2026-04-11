"""
Raw face-feature utilities

Submodules:
  - pyfeat_au: Action Units and 68x2 2D landmarks (py-feat)
  - batch_au_images: batch images -> AU/LM CSV, ``python -m raw_feature.batch_au_images --help``
  - export_images_base64: CSV paths -> Base64 JSONL, ``python -m raw_feature.export_images_base64 --help``
  - chatgpt_api_run: prompt + optional CSV / vision -> OpenAI API, ``python -m raw_feature.chatgpt_api_run --help``
  - test_api_first_rows: first row per CSV -> ``testapi.json`` / ``testapi.txt``, ``python -m raw_feature.test_api_first_rows --help``
  - batch_api_au_lm_rows: row-range batch au/lm/au+lm, split outputs, ``python -m raw_feature.batch_api_au_lm_rows --help``
  - score_batch_responses: ``batch_full.json`` + judge prompt -> model comparison, ``python -m raw_feature.score_batch_responses --help``
  - plot_score_summary: bar chart of ``winner_overall`` from ``scores.jsonl`` / ``scores_full.json``, ``python -m raw_feature.plot_score_summary --help``
"""

from .pyfeat_au import (
    PYFEAT_AU_COLUMNS,
    PYFEAT_LANDMARK_COLUMNS,
    PyFeatFaceOutput,
    format_au_caption,
    is_pyfeat_available,
    landmarks_flat_to_xy68,
    load_pyfeat_detector,
    pyfeat_import_error,
    run_pyfeat_au,
    run_pyfeat_face_features,
)

__all__ = [
    "PYFEAT_AU_COLUMNS",
    "PYFEAT_LANDMARK_COLUMNS",
    "PyFeatFaceOutput",
    "format_au_caption",
    "is_pyfeat_available",
    "landmarks_flat_to_xy68",
    "load_pyfeat_detector",
    "pyfeat_import_error",
    "run_pyfeat_au",
    "run_pyfeat_face_features",
]
