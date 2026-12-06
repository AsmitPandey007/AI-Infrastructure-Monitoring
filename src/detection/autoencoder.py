"""
Backward-compatibility alias for the PCA Reconstruction Error model.

Note: This module originally used PCA under the name "autoencoder". It has been
renamed accurately to PCA Reconstruction Error in `src.detection.pca_detector`.
The aliases below are preserved for compatibility with existing callers.
"""

from src.detection.pca_detector import (
    load_pca_detector as load_autoencoder,
    pca_reconstruction_score as autoencoder_score,
    save_pca_detector as save_autoencoder,
    train_pca_detector as train_autoencoder,
)

__all__ = [
    "train_autoencoder",
    "save_autoencoder",
    "load_autoencoder",
    "autoencoder_score",
]
