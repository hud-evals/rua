"""The robot step payloads a run's telemetry records: observations, inferences, video."""

from __future__ import annotations

from typing import Any, ClassVar, Literal, TypeAlias, cast

import numpy as np
from hud.types import ImageContent, Step
from pydantic import BaseModel, ConfigDict, Field, field_validator

# Schema tag of the robot step stream; the platform's trace viewer dispatches on it.
ROBOT_STEP_SCHEMA = "hud.robot.step.v1"

RobotStepSource: TypeAlias = Literal["observation", "inference", "video_segment"]

# What a state feature is: what the agent observes, the env's hidden state, or a part as the
# embodiment measures it.
FeatureRole: TypeAlias = Literal["state", "privileged", "measured"]
_CONTRACT_ROLES: dict[str, FeatureRole] = {"observation": "state", "privileged": "privileged"}

# How one robot request ended: played in full, played but ended short of a target, stopped early,
# refused or vetoed before playing anything, or ended with the episode.
RequestStatus: TypeAlias = Literal[
    "completed", "stopped_short", "cut_short", "refused", "vetoed", "ended"
]


def float32_shortest(values: Any) -> list[float]:
    """``values`` rounded to float32, each as the shortest decimal that reads back as itself."""
    return [float(str(x)) for x in np.asarray(values, dtype=np.float32).ravel()]


class StateFeature(BaseModel):
    """An observation feature group's values and, when the contract has them, their labels."""

    model_config = ConfigDict(extra="forbid")

    names: list[str] = Field(default_factory=list[str])
    values: list[float] = Field(default_factory=list[float])
    role: FeatureRole | None = None

    @field_validator("values")
    @classmethod
    def _float32(cls, values: list[float]) -> list[float]:
        return float32_shortest(values)


class ObservationStep(Step[RobotStepSource]):
    """What the robot reported at one control tick; ``tick`` pairs it with its ``InferenceStep``."""

    schema_tag: ClassVar[str] = ROBOT_STEP_SCHEMA
    source: RobotStepSource = "observation"

    tick: int = 0
    images: dict[str, ImageContent] = Field(default_factory=dict[str, ImageContent])
    state: dict[str, StateFeature] = Field(default_factory=dict[str, StateFeature])

    @classmethod
    def from_obs(
        cls,
        obs: dict[str, Any],
        *,
        tick: int = 0,
        obs_space: dict[str, Any] | None = None,
    ) -> ObservationStep:
        """Build a step's ``state`` from a raw ``robot`` obs, labelled by ``obs_space``.

        A feature takes its role from the contract feature that labels it.
        """
        obs_space = obs_space or {}
        state: dict[str, StateFeature] = {}
        for name, arr in obs.get("data", {}).items():
            if arr.ndim >= 2:
                continue  # camera frames travel as video, not per-tick images
            vec = arr.tolist()
            # Contract features keyed by this data key (as a dot segment) label the flat vector:
            # ordered slices that tile it become one group each (libero_pro), or one feature named
            # exactly like the key labels it whole (libero_ee_del). Otherwise it stays unlabelled.
            slices: list[tuple[int, int, str, list[str]]] = []
            direct: list[str] | None = None
            role: FeatureRole | None = None
            for feature_key, feature in obs_space.items():
                if name not in feature_key.split(".") or not isinstance(feature, dict):
                    continue
                feature_meta = cast("dict[str, Any]", feature)
                role = role or _CONTRACT_ROLES.get(str(feature_meta.get("role")))
                raw_names = feature_meta.get("names")
                labels = (
                    [str(n) for n in cast("list[Any]", raw_names)]
                    if isinstance(raw_names, list)
                    else []
                )
                order = feature_meta.get("order")
                if order is not None:
                    bounds = str(order).split("-")
                    slices.append(
                        (
                            int(bounds[0]),
                            int(bounds[-1]),
                            feature_key.split(".")[-1],
                            labels,
                        )
                    )
                elif feature_key.split(".")[-1] == name and len(labels) == len(vec):
                    direct = labels
            slices.sort()
            covered = [i for start, end, _, _ in slices for i in range(start, end + 1)]
            if covered == list(range(len(vec))):
                for start, end, key, labels in slices:
                    values = vec[start : end + 1]
                    state[key] = StateFeature(
                        names=labels if len(labels) == len(values) else [],
                        values=values,
                        role=role,
                    )
            elif direct is not None:
                state[name] = StateFeature(names=direct, values=vec, role=role)
            else:
                state[name] = StateFeature(values=vec, role=role)
        return cls(tick=tick, state=state)


class InferenceStep(Step[RobotStepSource]):
    """The ``[T, A]`` action rows one request played from one control tick.

    ``tick`` matches the paired observation. A direct-control request also records how it ended:
    ``status``, the refusal or veto ``reason``, and the ticks it ``played`` from ``tick + 1`` on.
    A refused or vetoed request has an empty chunk.
    """

    schema_tag: ClassVar[str] = ROBOT_STEP_SCHEMA
    source: RobotStepSource = "inference"

    tick: int = 0

    chunk: list[list[float]] = Field(default_factory=list[list[float]])
    chunk_length: int = 1
    # Per-action-dimension labels from the env contract, for the viewer's action plots.
    names: list[str] = Field(default_factory=list[str])
    status: RequestStatus | None = None
    reason: str | None = None
    played: int | None = None

    @field_validator("chunk")
    @classmethod
    def _float32(cls, chunk: list[list[float]]) -> list[list[float]]:
        return [float32_shortest(row) for row in chunk]


class VideoSegmentStep(Step[RobotStepSource]):
    """One CMAF (fragmented MP4) fragment of a camera's H.264 stream."""

    schema_tag: ClassVar[str] = ROBOT_STEP_SCHEMA
    source: RobotStepSource = "video_segment"

    camera: str = ""
    # Position in the camera's stream; ``index`` 0 is the init segment.
    index: int = 0
    # Control ticks per second of video time, which the viewer maps onto the video; the encoded
    # frame rate may be lower.
    fps: int = 10
    # A ``video`` content block (base64 MP4), which ingest offloads to S3 like an image.
    segment: dict[str, Any] = Field(default_factory=dict[str, Any])
