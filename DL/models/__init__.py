"""
Neural network models. Every model = one encoder (mlp / cnn / lstm / gru) on the shared backbone.
Use registry.build_model(). Importing this package selects the Keras backend first (see backend.py).
"""
from DL.models.backend import select_keras_backend

select_keras_backend()
