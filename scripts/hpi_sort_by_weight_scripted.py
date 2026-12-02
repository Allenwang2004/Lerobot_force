#!/usr/bin/env python
"""Weight sorting without a policy: replayed pick, scripted weighing, replayed place.

Fallback A of docs/project/THOR_TODO.md section 10.2. Same trial loop and outputs as
``scripts/hpi_sort_by_weight.py`` (src/lerobot/rollout/strategies/weight_sort.py), but both
phases replay recorded episodes, so no checkpoint, GPU or camera is needed. The object must be
placed where it was in the replayed pick episode.

    python scripts/hpi_sort_by_weight_scripted.py \\
      --robot.type=so101_follower --robot.port=/dev/ttyACM0 --robot.id=orange_robot \\
      --strategy.weigh_session_dir=outputs/weigh_routine/<session with empty + baseline runs> \\
      --strategy.heavy_bin=left \\
      --strategy.replay_repo_id=<hf user>/weight_sort --strategy.replay_root=~/datasets/weight_sort \\
      --strategy.pick_episode=<i> --strategy.place_left_episode=<j> --strategy.place_right_episode=<k>

For a stack of objects (one pick clip per level), give the pick clips in order instead of
--strategy.pick_episode; trial i replays the i-th one and the run ends after the last:

      --strategy.pick_episodes='[0,4,5,6]'

The arm returns to where it was at connect before the program exits (also on Ctrl+C), then
torque is released, so start with the arm resting in its home pose.
"""

import logging
from dataclasses import dataclass, field
from threading import Event
from types import SimpleNamespace
from typing import cast

from lerobot.configs import parser
from lerobot.robots import RobotConfig, make_robot_from_config, so_follower  # noqa: F401
from lerobot.rollout.context import HardwareContext, RolloutContext
from lerobot.rollout.robot_wrapper import ThreadSafeRobot
from lerobot.rollout.strategies.weight_sort import WeightSortStrategy, WeightSortStrategyConfig
from lerobot.utils.utils import init_logging

logger = logging.getLogger(__name__)


@dataclass
class ScriptedSortConfig:
    robot: RobotConfig
    strategy: WeightSortStrategyConfig = field(
        default_factory=lambda: WeightSortStrategyConfig(pick_source="replay", place_source="replay")
    )


def replay_only(strategy: WeightSortStrategyConfig) -> WeightSortStrategyConfig:
    """Force both phases to replay.

    The default factory above is not enough: as soon as any ``--strategy.*`` flag is given, draccus
    rebuilds the strategy config from the class defaults (``pick_source = place_source = "policy"``).
    """
    if "policy" in (strategy.pick_source, strategy.place_source):
        logger.info("This script replays both phases: pick_source and place_source set to 'replay'")
    strategy.pick_source = strategy.place_source = "replay"
    return strategy


@parser.wrap()
def sort_scripted(cfg: ScriptedSortConfig) -> None:
    replay_only(cfg.strategy)
    robot = make_robot_from_config(cfg.robot)
    robot.connect()
    wrapper = ThreadSafeRobot(robot)
    initial = {k: float(v) for k, v in wrapper.get_observation().items() if k.endswith(".pos")}
    hardware = HardwareContext(wrapper, None, initial)
    # With no policy phase the strategy reads only the robot config, the shutdown event and the hardware.
    ctx = cast(
        RolloutContext,
        SimpleNamespace(
            runtime=SimpleNamespace(cfg=SimpleNamespace(robot=cfg.robot), shutdown_event=Event()),
            hardware=hardware,
        ),
    )
    strategy = WeightSortStrategy(cfg.strategy)
    try:
        strategy.setup(ctx)
        strategy.run(ctx)
    except KeyboardInterrupt:
        logger.warning("Interrupted")
    finally:
        if wrapper.hardware_failure is None:
            WeightSortStrategy.return_to_initial_position(hardware)
        robot.disconnect()


def main() -> None:
    init_logging()
    sort_scripted()


if __name__ == "__main__":
    main()
