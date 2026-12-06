"""Video setup: validation, and that strain, group, wells and scale come from the confirmed setup, not file names."""

import json
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

from openwormlabs import meta, synth, videosetup
from openwormlabs.videosetup import SetupError, validate

GOOD = {"assay": "SWIM", "prep_date": "2026-01-05", "use_in_comparisons": True, "note": "",
        "wells": {"1": {"strain": "N2", "include": True}, "2": {"strain": "unc-13", "include": False}}}


def test_validate_normalises_a_good_setup():
    out = validate(GOOD, [1, 2])
    assert out["wells"]["2"] == {"strain": "unc-13", "include": False}
    assert out["prep_date"] == "2026-01-05" and out["scale"] is None


@pytest.mark.parametrize("change, match", [
    ({"assay": "RUN"}, "crawling or swimming"),
    ({"prep_date": "28/09/2026"}, "YYYY-MM-DD"),
    ({"wells": {"1": {"strain": "N2", "include": True}}}, "every well"),
    ({"wells": {"1": {"strain": "", "include": True}, "2": {"strain": "", "include": False}}}, "strain name"),
    ({"wells": {"1": {"strain": "N2", "include": False}, "2": {"strain": "N2", "include": False}}}, "at least one"),
    ({"wells": {"1": {"strain": "N2/x", "include": True}, "2": {"strain": "", "include": False}}}, "strain name"),
    ({"scale": {"p1": [0, 0], "p2": [3, 4], "length_mm": 1}}, "longer"),
    ({"scale": {"p1": [0, 0], "p2": [300, 400], "length_mm": -1}}, "positive"),
    ({"scale": {"p1": [0, 0], "length_mm": 1}}, "two points"),
    ({"use_in_comparisons": "yes"}, "true or false"),
])
def test_validate_rejects_mistakes(change, match):
    with pytest.raises(SetupError, match=match):
        validate({**GOOD, **change}, [1, 2])


def test_before_wells_are_known_one_strain_is_given():
    out = validate({**GOOD, "wells": {}, "strain": "N2"}, [])
    assert out["wells"] == {} and out["strain"] == "N2"
    with pytest.raises(SetupError, match="enter the strain"):
        validate({**GOOD, "wells": {}}, [])
    with pytest.raises(SetupError, match="not known yet"):
        validate(GOOD, [])


def test_scale_from_two_points():
    assert videosetup.scale_mm_per_px({"p1": [0, 0], "p2": [300, 400], "length_mm": 10}) == pytest.approx(10 / 500)


# --------------------------------------------------------------------------- meta reads the setup
VID = "N2_v1"  # the file N2/v1.avi: a folder named like a strain, which must never set the strain


def _tiny_video(path: Path, n: int = 12) -> None:
    rng = np.random.default_rng(0)
    path.parent.mkdir(parents=True, exist_ok=True)
    synth.write_video([np.full((64, 80), 150, np.uint8) + rng.integers(0, 5, (64, 80), dtype=np.uint8) for _ in range(n)], path, 10)


@pytest.fixture()
def project(tmp_path, monkeypatch):
    """A tiny project: one video with four wells found by the ROI stage, and an empty labels folder."""
    out, labels = tmp_path / "outputs", tmp_path / "labels"
    _tiny_video(tmp_path / "videos" / "N2" / "v1.avi")
    (out / "pipeline" / VID).mkdir(parents=True)
    labels.mkdir()
    wells = [{"well": k, "status": "analysed", "cx": 100.0 * k, "cy": 100.0, "r": 40.0} for k in (1, 2, 3, 4)]
    (out / "pipeline" / VID / "roi.json").write_text(json.dumps(
        {"assay": "SWIM", "shape": [400, 600], "wells": wells,
         "calibration": {"mm_per_px": 0.01, "source": "well pitch", "assumption": "9 mm pitch"}}))
    monkeypatch.setattr(meta, "outputs_root", lambda: out)
    monkeypatch.setattr(meta, "video_root", lambda: tmp_path / "videos")
    monkeypatch.setenv("OPENWORMLABS_LABELS_ROOT", str(labels))
    return tmp_path


def test_a_video_without_setup_is_listed_but_nothing_is_guessed(project):
    m = meta.get(VID)
    assert not m.ready and not m.setup_confirmed
    assert (m.assay, m.strain, m.group, m.prep_date, m.strain_of(1), m.group_of(1)) == ("", "", "", "", "", "")
    assert m.label == "v1" and m.folder == "N2"  # shown, never parsed
    assert any("not set up" in a for a in m.assumptions)
    assert m.mm_per_px == 0.01 and m.calibration_source == "well pitch"
    assert meta.blank_setup(VID) == {"assay": "", "prep_date": "", "strain": "", "scale": None, "use_in_comparisons": True,
                                     "note": "", "wells": {str(k): {"strain": "", "include": True} for k in (1, 2, 3, 4)}}


def test_confirmed_setup_gives_strain_per_well(project):
    s = {"assay": "SWIM", "prep_date": "2026-01-05", "use_in_comparisons": True, "note": "",
         "scale": {"p1": [0, 0], "p2": [0, 500], "length_mm": 9.0},
         "wells": {"1": {"strain": "unc-13", "include": True}, "2": {"strain": "N2", "include": True},
                   "3": {"strain": "N2", "include": False}, "4": {"strain": "N2", "include": True}}}
    videosetup.write(VID, s, meta.region_places(VID))
    m = meta.get(VID)
    assert m.setup_confirmed and m.ready and m.wells_checked and m.strain == "mixed"
    assert m.strain_of(1) == "unc-13" and m.strain_of(2) == "N2" and m.strain_of(3) == ""
    assert m.group_of(1) == "unc-13_2026-01-05" and m.group_of(2) == "N2_2026-01-05"
    assert m.mm_per_px == pytest.approx(9.0 / 500) and m.calibration_source == "scale line in setup"


def test_wells_found_after_setup_must_be_checked(project):
    videosetup.write(VID, {**GOOD, "wells": {}, "strain": "N2"}, {})  # set up before the ROI stage
    m = meta.get(VID)
    assert m.setup_confirmed and not m.wells_checked
    assert m.strain_of(3) == "N2"  # one strain for the whole video until the wells are checked


def test_a_crawling_plate_set_up_before_tracking_needs_no_well_check(project, tmp_path):
    (tmp_path / "outputs" / "pipeline" / VID / "roi.json").write_text(json.dumps({"assay": "CRAWL", "shape": [400, 600]}))
    videosetup.write(VID, {**GOOD, "assay": "CRAWL", "wells": {}, "strain": "N2"}, {})  # set up before the ROI stage
    m = meta.get(VID)
    assert m.wells_checked and m.strain_of(1) == "N2" and m.group_of(1) == "N2_2026-01-05"


def test_renumbered_wells_must_be_checked_again(project, tmp_path):
    """If the ROI stage numbers the wells differently, strains must not silently move to other wells."""
    wells = {str(k): {"strain": f"S{k}", "include": True} for k in (1, 2, 3, 4)}
    videosetup.write(VID, {**GOOD, "wells": wells}, meta.region_places(VID))
    assert meta.get(VID).wells_checked
    roi_path = tmp_path / "outputs" / "pipeline" / VID / "roi.json"
    roi = json.loads(roi_path.read_text())
    roi["wells"][0]["cx"], roi["wells"][1]["cx"] = roi["wells"][1]["cx"], roi["wells"][0]["cx"]  # wells 1 and 2 swap places
    roi_path.write_text(json.dumps(roi))
    assert not meta.get(VID).wells_checked
    videosetup.write(VID, {**GOOD, "wells": wells}, meta.region_places(VID))  # checked and confirmed again
    assert meta.get(VID).wells_checked


def test_features_older_than_the_setup_are_outdated(project, tmp_path):
    import os

    f = tmp_path / "outputs" / "pipeline" / VID / "features_tracks.csv"
    f.write_text("video_id\n")
    assert not meta.features_outdated(VID)  # no setup
    videosetup.write(VID, {**GOOD, "wells": {str(k): {"strain": "N2", "include": True} for k in (1, 2, 3, 4)}},
                     meta.region_places(VID))
    os.utime(f, (1, 1))
    assert meta.features_outdated(VID)
    f.write_text("video_id\n")  # features re-computed after the setup
    assert not meta.features_outdated(VID)


# --------------------------------------------------------------------------- the video folder
def test_video_folder_is_chosen_in_the_app_and_remembered(tmp_path, monkeypatch):
    monkeypatch.delenv("OPENWORMLABS_VIDEO_ROOT", raising=False)
    monkeypatch.setenv("OPENWORMLABS_LABELS_ROOT", str(tmp_path / "labels"))
    monkeypatch.setattr(meta, "outputs_root", lambda: tmp_path / "outputs")
    assert meta.video_root() is None and meta.load_all() == {}  # nothing set in configs/paths.yaml
    for bad in ("", "relative/folder", str(tmp_path / "missing")):
        with pytest.raises(ValueError, match="Not a folder"):
            meta.set_video_root(bad)
    _tiny_video(tmp_path / "my videos" / "a.avi")
    assert meta.set_video_root(f"  {tmp_path / 'my videos'}  ") == (tmp_path / "my videos").resolve()
    assert json.loads((tmp_path / "labels" / "settings.json").read_text())["video_root"] == str((tmp_path / "my videos").resolve())
    assert list(meta.load_all()) == ["a"]
    monkeypatch.setenv("OPENWORMLABS_VIDEO_ROOT", str(tmp_path / "elsewhere"))  # the environment variable wins
    assert meta.video_root() == (tmp_path / "elsewhere").resolve() and meta.load_all() == {}


@pytest.fixture()
def probe(tmp_path, monkeypatch):
    """An empty video folder; returns a function that adds a small video."""
    videos = tmp_path / "videos"
    monkeypatch.setattr(meta, "outputs_root", lambda: tmp_path / "outputs")
    monkeypatch.setattr(meta, "video_root", lambda: videos)
    monkeypatch.setenv("OPENWORMLABS_LABELS_ROOT", str(tmp_path / "labels"))
    return lambda rel: _tiny_video(videos / rel)


def test_videos_are_found_by_probing(probe, tmp_path):
    probe("plate A/my video 1.avi")
    ms = meta.load_all()
    assert list(ms) == ["plate_A_my_video_1"]
    m = ms["plate_A_my_video_1"]
    assert m.n_frames == 12 and m.nominal_fps == Fraction(10) and m.duration_s == pytest.approx(1.2)
    assert not m.ready  # nothing about the biology is known until it is set up
    assert Path(tmp_path / "outputs" / "videos" / "probe.json").exists()


def test_probed_ids_do_not_depend_on_other_files(probe):
    """A video keeps its id (and so its setup, labels and outputs) when other videos are added."""
    probe("day1/worm.avi")
    before = {k: m.path for k, m in meta.load_all().items()}
    probe("a_new/worm.avi")
    probe("day1/worm 2.avi")
    probe("day1/worm.2.avi")  # same id after cleaning as "worm 2": both get a hash of their path
    after = {k: m.path for k, m in meta.load_all().items()}
    assert all(after[k] == p for k, p in before.items())
    assert len(after) == 4 and len(set(after.values())) == 4


def test_an_unreadable_video_is_skipped(probe, tmp_path):
    probe("good.avi")
    (tmp_path / "videos" / "half copied.avi").write_bytes(b"RIFF\0\0\0\0AVI garbage")
    assert list(meta.load_all()) == ["good"]


@pytest.mark.parametrize("ext", [".avi", ".mp4", ".mov", ".mkv"])
def test_common_video_formats_are_found_and_decoded(probe, ext):
    from openwormlabs.io.video import VideoReader

    probe(f"clip{ext}")
    m = meta.load_all()["clip"]
    assert m.n_frames == 12 and m.nominal_fps == Fraction(10)
    with VideoReader(m.path) as r:
        assert sum(1 for _ in r.frames(0)) == 12
