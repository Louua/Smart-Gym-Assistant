"""Tests for the live camera session (core.live) with a scripted pose estimator."""

import numpy as np

from core.live import MIN_FRAMES_FOR_REPORT, LiveCoach, LiveSession
from scripts.simulate import squat_frame


def _squat_knees(reps: int) -> list[float]:
    one = (
        [170.0] * 10
        + list(np.linspace(170, 85, 15))
        + [85.0] * 5
        + list(np.linspace(85, 170, 15))
        + [170.0] * 10
    )
    return one * reps


class _ScriptedPose:
    """Stands in for MediaPipe: returns a known squat pose for each frame index."""

    def __init__(self, knees):
        self.knees = list(knees)
        self.shapes = []
        self.first_pixels = []

    def process_frame(self, bgr, frame_idx, timestamp_s):
        self.shapes.append(bgr.shape)
        self.first_pixels.append(int(bgr[0, 0, 0]))
        knee = self.knees[min(frame_idx, len(self.knees) - 1)]
        return squat_frame(frame_idx, timestamp_s, knee)

    def draw_skeleton(self, bgr_image, **_):
        return bgr_image

    def close(self):
        pass


class _Clock:
    def __init__(self, fps=30.0):
        self.t, self.dt = 0.0, 1.0 / fps

    def __call__(self):
        self.t += self.dt
        return self.t


def _coach(knees, mirror=False):
    pose = _ScriptedPose(knees)
    factory = lambda: LiveSession("Squats", side_override="right", mirror=mirror, clock=_Clock(), pose_estimator=pose)
    return LiveCoach(factory), pose


def _frame(w=480, h=480):
    return np.zeros((h, w, 3), dtype=np.uint8)


def test_live_session_counts_reps_and_builds_report():
    knees = _squat_knees(2)
    coach, _ = _coach(knees)
    for _ in knees:
        coach.process(_frame())

    snap = coach.snapshot()
    assert snap.rep_count == 2
    assert snap.rejected == 0
    assert snap.frames == len(knees)
    assert abs(snap.fps - 30.0) < 0.5
    assert snap.person_visible
    assert snap.last_rep is not None and snap.last_rep.valid
    assert snap.angle_history, "knee angle history is recorded for the live chart"

    result = coach.finish()
    assert result is not None
    assert result.source == "live camera"
    assert len([r for r in result.reps if r.valid]) == 2
    assert result.summary["overall_form"] > 0
    # finish() ends the workout: the next frame starts a fresh one.
    assert coach.snapshot() is None
    coach.process(_frame())
    assert coach.snapshot().rep_count == 0


def test_too_short_session_gives_no_report():
    coach, _ = _coach([170.0] * 5)
    for _ in range(MIN_FRAMES_FOR_REPORT - 1):
        coach.process(_frame())
    assert coach.finish() is None


def test_reset_and_configure_discard_the_current_workout():
    knees = _squat_knees(1)
    coach, _ = _coach(knees)
    for _ in knees:
        coach.process(_frame())
    assert coach.snapshot().rep_count == 1

    coach.reset()
    assert coach.snapshot() is None

    coach.process(_frame())
    coach.configure(lambda: None, settings_key="new")
    assert coach.snapshot() is None
    assert coach.settings_key == "new"


def test_mirror_and_downscale_are_applied_before_pose_estimation():
    coach, pose = _coach([170.0], mirror=True)
    img = np.zeros((720, 1280, 3), dtype=np.uint8)
    img[0, -1] = 200  # top-right pixel becomes top-left after mirroring
    coach.process(img)
    assert pose.shapes[0] == (360, 640, 3)
    assert pose.first_pixels[0] > 0


def test_coach_without_settings_passes_frames_through():
    coach = LiveCoach()
    img = _frame()
    assert coach.process(img) is img
    assert coach.snapshot() is None
    assert coach.finish() is None
