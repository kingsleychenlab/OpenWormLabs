"""Blinded labelling kit: the A/B mapping and re-scoring against the current head/tail output."""

import numpy as np

from openwormlabs.labelkit import current_call, pipeline_letter


def test_pipeline_letter_mapping():
    assert pipeline_letter(True) == "A" and pipeline_letter(False) == "B"


def _fake(head_first: int):
    det = np.zeros(3, dtype=[("frame", "i4")])
    det["frame"] = [5, 6, 7]
    sk = np.zeros((3, 49, 2), np.float32)
    sk[:, :, 0] = np.linspace(10, 58, 49)  # straight worm along x; point 0 at x = 10
    sk[:, :, 1] = 20
    H = {"head_is_first": np.full(3, head_first, np.int8), "p_head": np.full(3, 0.9, np.float32)}
    return {"v": (det, H, sk)}


def test_current_call_follows_physical_ends():
    k = {"video_id": "v", "frames": [5, 6, 7], "a_xy": [[10, 20]] * 3, "b_xy": [[58, 20]] * 3}
    assert current_call(k, _fake(+1))[0] == "A"  # current head = point 0 = end A
    assert current_call(k, _fake(-1))[0] == "B"  # a later version flips the head: the call follows it
    assert current_call(k, _fake(0))[0] is None  # no head call now -> unassigned, never counted as right or wrong


def test_current_call_refuses_unmatched_detection_and_ties():
    far = {"video_id": "v", "frames": [5, 6, 7], "a_xy": [[210, 220]] * 3, "b_xy": [[258, 220]] * 3}
    assert current_call(far, _fake(+1))[0] is None  # no detection near the labelled worm: not scored
    k = {"video_id": "v", "frames": [5, 6], "a_xy": [[10, 20], [58, 20]], "b_xy": [[58, 20], [10, 20]]}
    assert current_call(k, _fake(+1))[0] is None  # one vote each way: a tie is not scored


# --------------------------------------------------------------------------- review labels (app review screen)
import pytest  # noqa: E402

from openwormlabs import labelkit  # noqa: E402


def _bundle():
    """Frame 5: worm track 0 (run 10) along y=20, worm track 1 (run 11) along y=60, debris track 2.
    Frame 6: worm track 0 again. Masks are the skeletons' bounding boxes."""
    det = np.zeros(4, dtype=[("frame", "i4"), ("x0", "i4"), ("y0", "i4"), ("h", "i2"), ("w", "i2"), ("mask_off", "i8")])
    boxes = [(5, 10, 18, 5, 49), (5, 10, 58, 5, 49), (5, 100, 100, 4, 4), (6, 12, 18, 5, 49)]  # frame, x0, y0, h, w
    masks, off = [], 0
    for i, (f, x0, y0, h, w) in enumerate(boxes):
        det[i] = (f, x0, y0, h, w, off)
        bits = np.packbits(np.ones(h * w, np.uint8))
        masks.append(bits)
        off += len(bits)
    skel = np.full((4, 49, 2), np.nan, np.float32)
    for i, (y, dx) in enumerate([(20, 0), (60, 0), (None, 0), (20, 2)]):
        if y is not None:
            skel[i, :, 0] = np.linspace(10, 58, 49) + dx
            skel[i, :, 1] = y
    H = {"head_is_first": np.array([1, -1, 0, 1], np.int8), "p_head": np.array([0.9, 0.95, 0.5, 0.9], np.float32),
         "run_id": np.array([10, 11, -1, 10], np.int32)}
    return {"D": {"det": det, "masks": np.concatenate(masks)}, "H": H, "skel": skel,
            "det_track": np.array([0, 1, 2, 0]), "track_class": np.array([b"worm", b"worm", b"debris"])}


@pytest.fixture()
def labels_dir(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENWORMLABS_LABELS_ROOT", str(tmp_path))
    monkeypatch.setattr(labelkit, "_review_bundle", lambda vid: _bundle())
    monkeypatch.setattr(labelkit, "tracked", lambda vid: vid == "v")  # only video "v" has pipeline outputs
    return tmp_path


def test_review_labels_are_stored_validated_and_deleted(labels_dir):
    a = labelkit.add_review("v", {"kind": "notworm", "frame": 5, "x": 101, "y": 101}, n_frames=10)
    b = labelkit.add_review("v", {"kind": "head", "frame": 5, "x": 10, "y": 20, "frame2": 5, "x2": 58, "y2": 20, "blind": True}, 10)
    assert (a["id"], b["id"]) == (1, 2) and b["blind"] is True
    assert [r["kind"] for r in labelkit.read_review("v")] == ["notworm", "head"]
    assert labelkit.delete_review("v", 1) and not labelkit.delete_review("v", 1)
    assert [r["id"] for r in labelkit.read_review("v")] == [2]
    for bad, match in [({"kind": "maybe", "frame": 1, "x": 1, "y": 1}, "kind"),
                       ({"kind": "notworm", "frame": 10, "x": 1, "y": 1}, "frame"),
                       ({"kind": "notworm", "frame": 1.5, "x": 1, "y": 1}, "frame"),
                       ({"kind": "notworm", "frame": 1, "x": "a", "y": 1}, "x must be"),
                       ({"kind": "head", "frame": 1, "x": 1, "y": 1, "frame2": 2, "x2": 5, "y2": 5}, "same frame"),
                       ({"kind": "same", "frame": 1, "x": 1, "y": 1, "frame2": 1, "x2": 1, "y2": 1}, "same point")]:
        with pytest.raises(ValueError, match=match):
            labelkit.add_review("v", bad, 10)


def test_review_score_counts_agreement_with_the_current_tracking(labels_dir):
    add = lambda **k: labelkit.add_review("v", k, 10)
    add(kind="head", frame=5, x=10, y=20, frame2=5, x2=58, y2=20)             # run 10: pipeline head at x=10, right
    add(kind="head", frame=6, x=12, y=20, frame2=6, x2=60, y2=20, blind=True)  # run 10 again: one decision
    add(kind="head", frame=5, x=10, y=60, frame2=5, x2=58, y2=60, blind=True)  # run 11: pipeline head at x=58, wrong
    add(kind="head", frame=5, x=200, y=200, frame2=5, x2=250, y2=200)          # no worm there: not scored
    add(kind="same", frame=5, x=30, y=20, frame2=6, x2=30, y2=20)              # track 0 both times: agree
    add(kind="different", frame=5, x=30, y=20, frame2=6, x2=30, y2=20)         # pipeline says same: disagree
    add(kind="different", frame=5, x=30, y=20, frame2=5, x2=30, y2=60)         # tracks 0 and 1: agree
    add(kind="notworm", frame=5, x=101, y=101)                                 # debris: excluded, agree
    add(kind="notworm", frame=5, x=30, y=60)                                   # measured as a worm: disagree
    add(kind="notworm", frame=5, x=300, y=300)                                 # nothing there: not scored
    s = labelkit.score_review(["v"])
    assert s["head_labels"] == 4 and s["head_labels_not_scored"] == 1
    assert s["head_all"]["runs"] == 2 and s["head_all"]["correct"] == 1
    assert s["head_blind"]["runs"] == 2 and s["head_blind"]["correct"] == 1  # blind labels only: run 10 (frame 6), run 11
    assert (s["same"]["scored"], s["same"]["agree"]) == (1, 1)
    assert (s["different"]["scored"], s["different"]["agree"]) == (2, 1)
    assert (s["notworm"]["labels"], s["notworm"]["scored"], s["notworm"]["agree"]) == (3, 2, 1)
    md = labelkit.write_review_report(s).read_text()
    assert "| not a worm (excluded) | 3 | 2 | 1 | 50.0% |" in md


def test_det_at_needs_the_point_on_the_mask(labels_dir):
    D = _bundle()["D"]
    assert labelkit.det_at(D, 5, 30, 20) == 0 and labelkit.det_at(D, 5, 30, 60) == 1
    assert labelkit.det_at(D, 5, 30, 40) is None  # between the worms
    assert labelkit.det_at(D, 6, 30, 60) is None  # worm 1 is not in frame 6


def test_labels_of_an_untracked_video_are_listed_not_scored(labels_dir):
    labelkit.add_review("v", {"kind": "notworm", "frame": 5, "x": 101, "y": 101}, 10)
    labelkit.add_review("u", {"kind": "notworm", "frame": 5, "x": 101, "y": 101}, 10)
    s = labelkit.score_review()
    assert s["videos"] == 1 and s["videos_not_tracked"] == ["u"] and s["notworm"]["labels"] == 1
