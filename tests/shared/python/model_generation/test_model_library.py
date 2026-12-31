"""Local library persistence and cache behavior using a synthetic joint."""

import json
from io import BytesIO
from pathlib import Path
from unittest.mock import patch

import pytest

from shared.python.model_generation.library.model_library import (
    LibraryConfig,
    ModelCategory,
    ModelFormat,
    ModelLibrary,
    RepositorySource,
)

ARM = """<robot name="arm"><link name="arm"/><link name="hand"/>
  <joint name="wrist" type="continuous">
    <parent link="arm"/><child link="hand"/><axis xyz="1 0 0"/>
  </joint></robot>"""


@pytest.fixture
def config(tmp_path: Path) -> LibraryConfig:
    """Keep the model index and every cached copy inside this test."""
    return LibraryConfig(
        cache_dir=tmp_path / "cache", index_file=tmp_path / "index.json"
    )


def test_local_copy_survives_a_reload_and_removal(
    config: LibraryConfig, tmp_path: Path
) -> None:
    """The cache, editable copy and original must have independent files."""
    source = tmp_path / "Arm.urdf"
    source.write_text(ARM)
    meshes = tmp_path / "meshes"
    meshes.mkdir()
    (meshes / "part.obj").write_text("v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n")
    library = ModelLibrary(config)
    cached = library.add_local_model(
        source,
        category=ModelCategory.HUMANOID,
        description="Single wrist",
        tags=["fixture"],
        copy_to_library=True,
    )
    assert (cached.link_count, cached.joint_count, cached.dof_count) == (2, 1, 1)
    copy = library.create_editable_copy(cached.id, new_name="Arm variant")
    assert copy and copy.mesh_dir and copy.urdf_path
    assert copy.mesh_dir != meshes and copy.urdf_path != cached.urdf_path
    reopened = ModelLibrary(config)
    assert reopened.list_models(
        source="local", category="humanoid", tags=["missing", "fixture"], search="WRIST"
    ) == [cached]
    assert reopened.list_models(source=RepositorySource.LOCAL) == [cached, copy]
    assert reopened.remove_model(cached.id, delete_files=True)
    assert cached.urdf_path and not cached.urdf_path.exists()
    assert (copy.mesh_dir / "part.obj").read_bytes() == (
        meshes / "part.obj"
    ).read_bytes()
    assert source.read_text() == ARM
    restored = ModelLibrary(config)
    assert restored.get_model(cached.id) is None
    parsed = restored.load_model(copy.id)
    assert parsed and not parsed.read_only and parsed.get_parent("hand") == "arm"


def test_missing_and_malformed_inputs(config: LibraryConfig, tmp_path: Path) -> None:
    """A corrupt index or a vanished source must not supply a usable model."""
    config.index_file.write_text("{invalid")
    library = ModelLibrary(config)
    source = tmp_path / "broken.urdf"
    with pytest.raises(FileNotFoundError, match="broken.urdf"):
        library.add_local_model(source)
    source.write_text("<robot>")
    entry = library.add_local_model(source)
    assert library.load_model(entry.id) is None
    source.unlink()
    assert library.load_model(entry.id) is None
    assert library.create_editable_copy(entry.id) is None


def test_catalog_and_download_are_cached_offline(config: LibraryConfig) -> None:
    """Mock only the network boundary and reload the URDF from its saved index."""
    library = ModelLibrary(config)
    library.add_repository("samples", owner="example", repo="examples", path="fixtures")
    url = "https://example.invalid/arm.urdf"
    listing = [
        {"type": "file", "name": "arm.urdf", "download_url": url},
        {"type": "file", "name": "notes.txt"},
    ]

    def deliver(source: str, destination: Path) -> None:
        assert source == url
        destination.write_text(ARM)

    response = BytesIO(json.dumps(listing).encode())
    with (
        patch("urllib.request.urlopen", return_value=response),
        patch("urllib.request.urlretrieve", side_effect=deliver) as retrieve,
    ):
        (entry,) = library.refresh_repository("samples")
        assert entry.model_format == ModelFormat.URDF and not entry.is_cached
        model = library.load_model(entry.id)
        assert model and model.read_only and model.get_joint("wrist")
        reloaded = ModelLibrary(config).load_model(entry.id)
        assert reloaded and reloaded.get_parent("hand") == "arm"
        retrieve.assert_called_once_with(url, entry.urdf_path)


def test_unavailable_source_never_becomes_a_cached_copy(config: LibraryConfig) -> None:
    """A failed retrieval leaves only the original uncached catalog entry."""
    library = ModelLibrary(config)
    url = "https://example.invalid/part.urdf"
    with patch("urllib.request.urlretrieve", side_effect=OSError("offline")) as fetch:
        library.add_repository("part", repo_type="url", url=url)
        (entry,) = library.refresh_repository("part")
        assert library.create_editable_copy(entry.id) is None
        fetch.assert_called_once()
    restored = ModelLibrary(config)
    assert restored.list_models(source=RepositorySource.URL) == [entry]
    assert not entry.is_cached and entry.urdf_path is None
    assert restored.list_models(source=RepositorySource.LOCAL) == []
