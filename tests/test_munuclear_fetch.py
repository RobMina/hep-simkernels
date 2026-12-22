"""munuclear's library download when two pytest-xdist workers (or two jobs sharing one cache) fetch the same release
asset at once: both get the checked file and the cache holds no temporary files. With a hep-simlib older than the
pairing in the README (one shared "<file>.part" name), the first fetch moved the other's temporary file into place
and the second failed with FileNotFoundError at its checksum or its rename (in the nightly:
test_munuclear.py::test_heldout_geant4_summaries)."""
import hashlib
import json

from hepsimlib.library import registry

from hepsimkernels import munuclear as N


def test_concurrent_fetches_of_one_library_both_succeed(tmp_path, monkeypatch):
    src = tmp_path / "release" / "munuclear_toy_v1.npz"
    src.parent.mkdir()
    payload = bytes(range(256)) * 4100                  # a little over 1 MiB: read in more than one block
    src.write_bytes(payload)
    entry = {"file": src.name, "sha256": hashlib.sha256(payload).hexdigest(), "url": src.as_uri(),
             "name": "core.munuclear.toy", "version": 1}
    reg_json = tmp_path / "registry.json"
    reg_json.write_text(json.dumps({"core.munuclear.toy@1": entry}))
    cache = tmp_path / "cache"
    monkeypatch.setattr(N, "REGISTRY", reg_json)
    monkeypatch.setenv(N.CACHE_ENV, str(cache))

    real = registry.urllib.request.urlopen
    started, nested = [], []

    class Reader:
        """The first download's response: the other worker's whole fetch runs while this one is mid-download."""

        def __init__(self, r):
            self.r = r

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            self.r.close()

        def read(self, n):
            if not started:                                 # only the outer download starts the other fetch
                started.append(True)
                nested.append(N.library_path("core.munuclear.toy@1"))
            return self.r.read(n)

    monkeypatch.setattr(registry.urllib.request, "urlopen", lambda url: Reader(real(url)))
    p = N.library_path("core.munuclear.toy@1")
    assert nested == [p] and p.parent == cache
    assert p.read_bytes() == payload
    assert sorted(f.name for f in cache.iterdir()) == [src.name]      # no "<file>...part" left behind
