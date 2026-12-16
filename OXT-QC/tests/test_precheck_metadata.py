import json
import numpy as np
import pytest
import zarr

from common.replay_buffer import ReplayBuffer
from precheck_metadata import check_dataset, main


@pytest.mark.parametrize("compressors", ["disk", "default", None])
def test_dict_export_reports_stored_image_compression(tmp_path, compressors):
    dataset_path = tmp_path / "example.zarr"
    buffer = ReplayBuffer.create_from_path(str(dataset_path), mode="a")
    episode = {
        "camera_ego_rgb": np.zeros((4, 8, 8, 3), dtype=np.uint8),
        "camera_ego_depth": np.zeros((4, 8, 8), dtype=np.uint16),
        "tactile_image": np.zeros((4, 8, 8), dtype=np.uint8),
        "right_tactile_data_tip": np.zeros((4, 1, 8, 8, 3), dtype=np.uint8),
        "timestamps": np.arange(4, dtype=np.float64) / 30,
    }
    buffer.add_episode(episode, compressors=compressors)
    output_dir = tmp_path / "output"

    main([str(dataset_path), "--output-dir", str(output_dir), "--no-metadata"])

    result = json.loads((output_dir / "dict.json").read_text())
    compressor = ReplayBuffer.resolve_compressor(compressors)
    expected = compressor.get_config() if compressor is not None else None
    for key in episode:
        assert result[key]["shape"] == list(episode[key].shape)
        assert result[key]["dtype"] == str(episode[key].dtype)
        if key == "timestamps":
            assert "compression" not in result[key]
        else:
            assert result[key]["compression"] == expected
    assert "compression" not in result["meta/episode_ends"]


@pytest.mark.parametrize("compressed", [True, False])
def test_dict_export_zarr_v3_image_compression(tmp_path, compressed):
    dataset_path = tmp_path / "v3.zarr"
    root = zarr.open_group(str(dataset_path), mode="w", zarr_format=3)
    data = root.create_group("data")
    compressors = [zarr.codecs.ZstdCodec(level=5)] if compressed else []
    image = data.create_array(
        "camera_ego_rgb", data=np.zeros((4, 8, 8, 3), dtype=np.uint8),
        compressors=compressors,
    )

    _, summary = check_dataset(dataset_path)

    assert summary["dict_export"]["camera_ego_rgb"]["compression"] == [
        codec.to_dict() for codec in image.compressors
    ]


def test_state_action_dict_export_and_pid_label(tmp_path):
    dataset_path = tmp_path / "action.zarr"
    buffer = ReplayBuffer.create_from_path(str(dataset_path), mode="a")
    buffer.add_episode({
        "camera_ego_rgb": np.zeros((4, 8, 8, 3), dtype=np.uint8),
        "right_wrist_pose": np.zeros((4, 6)),
        "right_hand_joints": np.zeros((4, 2)),
        "right_hand_joints_idx": np.tile(np.array([1, 2]), (4, 1)),
        "right_hand_joints_action": np.zeros((4, 2)),
        "timestamps": np.arange(4, dtype=np.float64) / 30,
    })
    output_dir = tmp_path / "output"

    main([str(dataset_path), "--output-dir", str(output_dir)])

    result = json.loads((output_dir / "dict.json").read_text())
    assert result["right_hand_joints"]["action_key"] == "right_hand_joints_action"
    assert result["right_hand_joints_action"]["state_key"] == "right_hand_joints"
    assert result["right_wrist_pose"]["action_key"] is None
    metadata = json.loads((output_dir / "metadata.json").read_text())
    assert metadata["label"] == ["pid_action_involved"]
    report = json.loads((output_dir / "precheck_report.json").read_text())
    checks = {c["name"]: c for c in report["datasets"][0]["checks"]}
    assert checks["state_action_coverage"]["status"] == "warn"
    assert checks["state_action_coverage"]["detail"]["state_only"] == ["right_wrist_pose"]


def _random_walk(rng, length, dims):
    return np.cumsum(rng.normal(size=(length, dims)), axis=0)


def _shift(state, frames):
    """action[t] = state[t + frames], holding the last value at the end."""
    return np.concatenate([state[frames:], np.repeat(state[-1:], frames, axis=0)])


def _action_dataset(tmp_path, episodes):
    dataset_path = tmp_path / "action.zarr"
    buffer = ReplayBuffer.create_from_path(str(dataset_path), mode="a")
    for state, action in episodes:
        length = state.shape[0]
        buffer.add_episode({
            "camera_ego_rgb": np.zeros((length, 4, 4, 3), dtype=np.uint8),
            "right_arm_joints": state,
            "right_arm_joints_action": action,
            "timestamps": np.arange(length, dtype=np.float64) / 30,
        })
    return check_dataset(dataset_path)


@pytest.mark.parametrize("frames", [0, 3, -2])
def test_shifted_action_fails(tmp_path, frames):
    rng = np.random.default_rng(0)
    episodes = []
    for _ in range(3):
        state = _random_walk(rng, 60, 7)
        action = _shift(state, frames) if frames >= 0 else np.concatenate([np.repeat(state[:1], -frames, axis=0), state[:frames]])
        episodes.append((state, action))
    report, summary = _action_dataset(tmp_path, episodes)
    check = summary["dict_export"]["right_arm_joints_action"]["state_shift_check"]
    statuses = {c.name: c.status for c in report.checks}
    assert check["status"] == "shifted" and check["shift_frames"] == frames
    assert check["episodes_shifted"] == check["episodes_checked"] == 3
    assert statuses["state_action_shift::right_arm_joints_action"] == "fail"


def test_real_controller_target_passes(tmp_path):
    rng = np.random.default_rng(1)
    episodes = []
    for _ in range(3):
        state = _random_walk(rng, 60, 7)
        target = _shift(state, 2) + rng.normal(scale=0.05, size=state.shape)
        episodes.append((state, target))
    report, summary = _action_dataset(tmp_path, episodes)
    check = summary["dict_export"]["right_arm_joints_action"]["state_shift_check"]
    assert check["status"] == "independent" and "shift_frames" not in check
    assert {c.name: c.status for c in report.checks}["state_action_shift::right_arm_joints_action"] == "pass"


def test_partially_shifted_action_warns(tmp_path):
    rng = np.random.default_rng(2)
    episodes = [(s, _shift(s, 1)) for s in (_random_walk(rng, 40, 7),)]
    episodes += [(s, s + rng.normal(scale=0.1, size=s.shape)) for s in (_random_walk(rng, 40, 7) for _ in range(3))]
    report, summary = _action_dataset(tmp_path, episodes)
    check = summary["dict_export"]["right_arm_joints_action"]["state_shift_check"]
    assert check["status"] == "partially_shifted" and check["episodes_shifted"] == 1
    assert {c.name: c.status for c in report.checks}["state_action_shift::right_arm_joints_action"] == "warn"


def test_constant_state_is_undetermined(tmp_path):
    state = np.ones((20, 7))
    report, summary = _action_dataset(tmp_path, [(state, state.copy())])
    check = summary["dict_export"]["right_arm_joints_action"]["state_shift_check"]
    assert check["status"] == "undetermined" and check["episodes_constant"] == 1


@pytest.mark.parametrize("kind", ["step", "target_minus_state"])
def test_delta_action_fails(tmp_path, kind):
    rng = np.random.default_rng(4)
    episodes = []
    for _ in range(3):
        state = _random_walk(rng, 60, 7) + 5.0
        if kind == "step":
            action = np.vstack([np.diff(state, axis=0), np.zeros((1, 7))])
        else:
            action = _shift(state, 2) + rng.normal(scale=0.05, size=state.shape) - state
        episodes.append((state, action))
    report, summary = _action_dataset(tmp_path, episodes)
    check = summary["dict_export"]["right_arm_joints_action"]["state_delta_check"]
    assert check["status"] == "delta" and check["episodes_delta"] == 3
    assert {c.name: c.status for c in report.checks}["state_action_delta::right_arm_joints_action"] == "fail"


def test_absolute_action_passes_delta_check(tmp_path):
    rng = np.random.default_rng(5)
    episodes = [(s, _shift(s, 2) + rng.normal(scale=0.05, size=s.shape)) for s in (_random_walk(rng, 60, 7) for _ in range(3))]
    report, summary = _action_dataset(tmp_path, episodes)
    check = summary["dict_export"]["right_arm_joints_action"]["state_delta_check"]
    assert check["status"] == "absolute" and check["median_score"] < 0.5
    origin = summary["dict_export"]["right_arm_joints"]["state_origin_check"]
    assert origin["status"] == "absolute"
    assert "state_origin::right_arm_joints" not in {c.name for c in report.checks}


def test_state_relative_to_episode_start_warns(tmp_path):
    rng = np.random.default_rng(6)
    episodes = []
    for _ in range(3):
        state = _random_walk(rng, 40, 7)
        state -= state[0]
        episodes.append((state, _shift(state, 1) + rng.normal(scale=0.05, size=state.shape)))
    report, summary = _action_dataset(tmp_path, episodes)
    origin = summary["dict_export"]["right_arm_joints"]["state_origin_check"]
    assert origin == {"episodes_checked": 3, "episodes_zero_start": 3, "status": "relative_to_start"}
    assert {c.name: c.status for c in report.checks}["state_origin::right_arm_joints"] == "warn"


def test_action_nonfinite_and_dtype(tmp_path):
    rng = np.random.default_rng(3)
    state = _random_walk(rng, 30, 7)
    action = state + rng.normal(scale=0.1, size=state.shape)
    action[5, 2] = np.nan
    report, summary = _action_dataset(tmp_path, [(state, action)])
    assert summary["dict_export"]["right_arm_joints_action"]["nonfinite_count"] == 1
    statuses = {c.name: c.status for c in report.checks}
    assert statuses["state_action_nonfinite::right_arm_joints_action"] == "fail"
    assert summary["dict_export"]["right_arm_joints_action"]["state_shift_check"]["status"] == "independent"

    report, summary = _action_dataset(tmp_path / "int", [(state, np.round(state * 100).astype(np.int32))])
    assert {c.name: c.status for c in report.checks}["state_action_dtype::right_arm_joints_action"] == "fail"


def test_no_action_keeps_merged_labels(tmp_path):
    from precheck_metadata import build_renderable_metadata
    merge = tmp_path / "metadata.json"
    merge.write_text(json.dumps({"label": ["umi", "pid_action_involved"]}))
    summary = {"num_frames": 4, "num_episodes": 1, "state_action": {"has_action": False}}
    metadata, _ = build_renderable_metadata([summary], "Demo", merge)
    assert metadata["label"] == ["umi"]
