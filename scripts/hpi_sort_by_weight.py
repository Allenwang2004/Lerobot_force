#!/usr/bin/env python
"""Weight sorting on the SO-101: GR00T picks, a scripted routine weighs, GR00T places left/right.

Same flags as ``lerobot-rollout``; this script only registers ``--strategy.type=weight_sort``
(src/lerobot/rollout/strategies/weight_sort.py) before running it. Example (Thor, N1.7):

    python scripts/hpi_sort_by_weight.py \\
      --strategy.type=weight_sort \\
      --strategy.weigh_session_dir=outputs/weigh_routine/<session with empty + baseline runs> \\
      --strategy.heavy_bin=right \\
      --policy.path=<checkpoint> --policy.base_model_path=nvidia/GR00T-N1.7-3B --policy.n_action_steps=8 \\
      --robot.type=so101_follower --robot.port=/dev/ttyACM0 --robot.id=orange_robot \\
      --robot.cameras="<same as the recorded demonstrations>" \\
      --task="Pick up the object" --device=cuda \\
      --inference.type=rtc --inference.rtc.enabled=True --inference.rtc.execution_horizon=8 \\
      --inference.queue_threshold=0

Per trial the terminal asks for the object; results go to outputs/weight_sort/<timestamp>/.
"""

import lerobot.rollout.strategies.weight_sort  # noqa: F401  (registers --strategy.type=weight_sort)
from lerobot.scripts.lerobot_rollout import main

if __name__ == "__main__":
    main()
