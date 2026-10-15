import dopeval
import dopeval.codecs as codecs
import dopeval.gates as gates
import dopeval.metrics as metrics
import dopeval.suites as suites


def test_top_level_exports_remain_the_authoring_api_only():
    assert dopeval.__all__ == (
        "TestSplits",
        "batch_metric",
        "execution",
        "metric",
        "test",
    )
    assert not hasattr(dopeval, "Outcome")
    assert not hasattr(dopeval, "ResultCodec")
    assert not hasattr(dopeval, "RunEnvironment")
    for name in ("BaselineFloor", "GateScope", "RegressionLimit", "Threshold"):
        assert not hasattr(dopeval, name)


def test_supported_types_are_exported_only_by_their_owning_modules():
    assert codecs.__all__ == ("ResultCodec",)
    assert gates.__all__ == (
        "BaselineFloor",
        "GateScope",
        "RegressionLimit",
        "Threshold",
    )
    assert metrics.__all__ == ("Outcome",)
    assert suites.__all__ == ("RunEnvironment",)

    assert codecs.ResultCodec.__module__ == "dopeval.codecs"
    for name in gates.__all__:
        assert getattr(gates, name).__module__ == "dopeval.gates"
    assert metrics.Outcome.__module__ == "dopeval.metrics"
    assert suites.RunEnvironment.__module__ == "dopeval.suites"
