"""
Picks the Keras 3 backend before keras is imported: the first installed of tensorflow, torch, jax.
Set the KERAS_BACKEND environment variable to choose one yourself.
"""
import importlib.util
import os

SUPPORTED_BACKENDS: tuple[str, ...] = ("tensorflow", "torch", "jax")


def select_keras_backend() -> None:
    if "KERAS_BACKEND" in os.environ:
        return
    for backend in SUPPORTED_BACKENDS:
        if importlib.util.find_spec(backend) is not None:
            os.environ["KERAS_BACKEND"] = backend
            return
