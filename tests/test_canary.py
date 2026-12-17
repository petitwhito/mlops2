"""Regression tests for the canary state machine in level2.py.

fastapi / mlflow / pandas are replaced by small stubs before level2 is
imported, so the tests run with the standard library only: no MLflow
server, no network, no installed web stack required.

Run from the repository root:
    python -m unittest discover -s tests -v
"""

import importlib.util
import sys
import types
import unittest
from pathlib import Path
from unittest import mock

LEVEL2_PATH = Path(__file__).resolve().parent.parent / "level2.py"

PREDICT_ARGS = dict(
    Age=50,
    Sex=1,
    ChestPainType=1,
    RestingBP=140,
    Cholesterol=250,
    FastingBS=0,
    RestingECG=1,
    MaxHR=150,
    ExerciseAngina=0,
    Oldpeak=1.0,
    ST_Slope=1,
)

DEFAULT_URI = "models:/heart_disease_model/1"
LATEST_URI = "models:/heart_disease_model/latest"


class FakeModel:
    def __init__(self, uri):
        self.uri = uri

    def predict(self, df):
        return [1]


class HTTPException(Exception):
    def __init__(self, status_code, detail=None):
        super().__init__(detail)
        self.status_code = status_code
        self.detail = detail


def load_level2():
    """Import level2.py fresh, with stubbed fastapi/mlflow/pandas.

    Returns (module, load_calls) where load_calls records every MLflow
    model URI the module asked to load, in order.
    """
    load_calls = []

    fastapi = types.ModuleType("fastapi")

    class FakeApp:
        def post(self, path):
            def decorator(fn):
                return fn

            return decorator

    fastapi.FastAPI = FakeApp
    fastapi.HTTPException = HTTPException

    mlflow = types.ModuleType("mlflow")
    mlflow.set_tracking_uri = lambda uri=None: None

    def fake_load_model(uri):
        load_calls.append(uri)
        return FakeModel(uri)

    mlflow.sklearn = types.SimpleNamespace(load_model=fake_load_model)

    pandas = types.ModuleType("pandas")
    pandas.DataFrame = lambda rows, columns=None: rows

    stubs = {"fastapi": fastapi, "mlflow": mlflow, "pandas": pandas}
    saved = {name: sys.modules.get(name) for name in stubs}
    sys.modules.update(stubs)
    try:
        spec = importlib.util.spec_from_file_location("level2_under_test", LEVEL2_PATH)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    finally:
        for name, previous in saved.items():
            if previous is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = previous
    return module, load_calls


class CanaryStateTest(unittest.TestCase):
    def setUp(self):
        self.level2, self.load_calls = load_level2()

    def predict_with_roll(self, roll):
        with mock.patch.object(self.level2.random, "random", return_value=roll):
            return self.level2.predict(**PREDICT_ARGS)

    def test_update_before_first_predict_preserves_next_model(self):
        # Natural deployment flow: start the service, push the canary
        # version, then serve traffic. The first /predict must not
        # silently reload the default version over the canary.
        self.level2.update_model()
        self.assertEqual(self.level2.next_model.uri, LATEST_URI)

        result = self.predict_with_roll(0.99)  # >= p -> next model

        self.assertEqual(result["model_used"], "next")
        self.assertEqual(self.level2.next_model.uri, LATEST_URI)
        self.assertEqual(self.level2.current_model.uri, DEFAULT_URI)
        # Only the missing current model is loaded during predict.
        self.assertEqual(self.load_calls, [LATEST_URI, DEFAULT_URI])

    def test_accept_without_next_model_is_a_conflict(self):
        # Nothing was ever loaded or updated: accepting must fail loudly
        # instead of reporting success and leaving current_model = None.
        with self.assertRaises(HTTPException) as ctx:
            self.level2.accept_next_model()
        self.assertEqual(ctx.exception.status_code, 409)
        self.assertIsNone(self.level2.current_model)
        self.assertIsNone(self.level2.next_model)

    def test_first_predict_loads_default_model_once(self):
        # At startup current and next are the same model: one load,
        # shared by both slots.
        result = self.predict_with_roll(0.0)  # < p -> current model

        self.assertEqual(result["model_used"], "current")
        self.assertEqual(self.load_calls, [DEFAULT_URI])
        self.assertIs(self.level2.current_model, self.level2.next_model)

    def test_accept_after_update_promotes_next_model(self):
        self.predict_with_roll(0.0)
        self.level2.update_model()
        self.level2.accept_next_model()

        self.assertEqual(self.level2.current_model.uri, LATEST_URI)
        result = self.predict_with_roll(0.0)
        self.assertEqual(result["model_used"], "current")
        self.assertEqual(self.level2.current_model.uri, LATEST_URI)

    def test_canary_routing_threshold(self):
        self.predict_with_roll(0.0)  # warm up both slots
        self.level2.update_model()

        self.assertEqual(self.predict_with_roll(0.79)["model_used"], "current")
        self.assertEqual(self.predict_with_roll(0.81)["model_used"], "next")


if __name__ == "__main__":
    unittest.main()
