"""CPU scheduling contract for low-VRAM sequential geometry workers."""
import json
from pathlib import Path

import pytest

from meshaxiom.config import load_config
from meshaxiom.contracts import MeshAxiomError
from meshaxiom.pipeline import MeshAxiomPipeline


class Worker:
    def __init__(self, stage, events):
        self.stage = stage
        self.events = events

    def close(self):
        self.events.append(("close", self.stage))


def test_sequential_geometry_never_keeps_both_stage_workers(tmp_path, monkeypatch):
    events = []
    config = {"schema_version": 1, "runtime": {
        "geometry_worker_residency": "sequential",
        "gpu_lock_directory": str(tmp_path / "locks"),
    }}
    image = tmp_path / "source.png"
    image.write_bytes(b"input")
    monkeypatch.setattr("meshaxiom.pipeline.check_assets", lambda *a, **k: [])

    def prepare(source, destination, *, background):
        destination.write_bytes(source.read_bytes())
        return {"background": background}

    monkeypatch.setattr("meshaxiom.pipeline.prepare_image", prepare)

    def run(self, stage, request, output):
        # This is a worker-process surrogate, not a mock of the pipeline's stage scheduling.
        assert stage not in self._workers
        assert not self._workers, "a previous stage is still resident"
        events.append(("start", stage))
        self._workers[stage] = Worker(stage, events)
        if stage == "topology":
            mesh = output / "mesh.obj"
            mesh.write_text("v 0 0 0\n")
            (output / "geometry_report.json").write_text(json.dumps({
                "status": "COMPLETE", "artifacts": {"obj": {"path": str(mesh)}}
            }))

    monkeypatch.setattr(MeshAxiomPipeline, "_run_worker", run)
    with MeshAxiomPipeline(config) as pipeline:
        for name in ("first", "second"):
            result = pipeline.generate(image, tmp_path / name, background="keep")
            assert result["status"] == "complete"
            assert Path(result["artifacts"]["obj"]["path"]).exists()
    assert events == [
        ("start", "vertex"), ("close", "vertex"), ("start", "topology"),
        ("close", "topology"), ("start", "vertex"), ("close", "vertex"),
        ("start", "topology"), ("close", "topology"),
    ]


@pytest.mark.parametrize("value", [[], {}, "invalid", None, 1])
def test_invalid_geometry_worker_residency_is_a_config_error(value):
    with pytest.raises(MeshAxiomError, match="geometry_worker_residency"):
        load_config({"schema_version": 1, "runtime": {"geometry_worker_residency": value}})


def test_default_mode_keeps_both_workers_across_requests(tmp_path, monkeypatch):
    events = []
    image = tmp_path / "source.png"
    image.write_bytes(b"input")
    monkeypatch.setattr("meshaxiom.pipeline.check_assets", lambda *a, **k: [])

    def prepare(source, destination, *, background):
        destination.write_bytes(source.read_bytes())
        return {"background": background}

    monkeypatch.setattr("meshaxiom.pipeline.prepare_image", prepare)

    def run(self, stage, request, output):
        if stage not in self._workers:
            events.append(("start", stage))
            self._workers[stage] = Worker(stage, events)
        if stage == "topology":
            mesh = output / "mesh.obj"
            mesh.write_text("v 0 0 0\n")
            (output / "geometry_report.json").write_text(json.dumps({
                "status": "COMPLETE", "artifacts": {"obj": {"path": str(mesh)}}
            }))

    monkeypatch.setattr(MeshAxiomPipeline, "_run_worker", run)
    with MeshAxiomPipeline({"schema_version": 1, "runtime": {
        "gpu_lock_directory": str(tmp_path / "locks")
    }}) as pipeline:
        assert pipeline.config["runtime"]["geometry_worker_residency"] == "resident"
        for name in ("first", "second"):
            pipeline.generate(image, tmp_path / name, background="keep")
        assert set(pipeline._workers) == {"vertex", "topology"}
    assert events == [
        ("start", "vertex"), ("start", "topology"),
        ("close", "vertex"), ("close", "topology"),
    ]


def test_sequential_topology_failure_closes_new_worker(tmp_path, monkeypatch):
    events = []
    image = tmp_path / "source.png"
    image.write_bytes(b"input")
    monkeypatch.setattr("meshaxiom.pipeline.check_assets", lambda *a, **k: [])

    def prepare(source, destination, *, background):
        destination.write_bytes(source.read_bytes())
        return {"background": background}

    monkeypatch.setattr("meshaxiom.pipeline.prepare_image", prepare)

    def run(self, stage, request, output):
        events.append(("start", stage))
        self._workers[stage] = Worker(stage, events)
        if stage == "topology":
            raise MeshAxiomError("injected topology failure")

    monkeypatch.setattr(MeshAxiomPipeline, "_run_worker", run)
    with MeshAxiomPipeline({"schema_version": 1, "runtime": {
        "geometry_worker_residency": "sequential",
        "gpu_lock_directory": str(tmp_path / "locks"),
    }}) as pipeline:
        with pytest.raises(MeshAxiomError, match="injected topology failure"):
            pipeline.generate(image, tmp_path / "failed", background="keep")
        assert pipeline._workers == {}
    assert events == [
        ("start", "vertex"), ("close", "vertex"),
        ("start", "topology"), ("close", "topology"),
    ]
    assert json.loads((tmp_path / "failed/status.json").read_text())["status"] == "failed"
