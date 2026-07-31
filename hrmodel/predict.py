"""Shim so ``python -m hrmodel.predict`` works as documented."""

from hrmodel.model.predict import app, main, predict_date  # noqa: F401

if __name__ == "__main__":
    app()
