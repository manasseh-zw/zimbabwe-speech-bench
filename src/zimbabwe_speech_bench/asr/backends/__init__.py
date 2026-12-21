"""Model libraries are imported lazily inside their separate remote environments."""


def load(settings):
    name = settings["backend"]
    if name == "omni":
        from .omni import Omni

        return Omni(settings)
    if name in {"ctc", "sunflower"}:
        from .transformers import Transformers

        return Transformers(settings)
    if name == "parakeet":
        from .parakeet import Parakeet

        return Parakeet(settings)
    raise ValueError(f"Unknown backend: {name}")
