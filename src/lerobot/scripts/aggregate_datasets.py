#!/usr/bin/env python

# Copyright 2026 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""CLI wrapper around lerobot.datasets.aggregate.aggregate_datasets.

Merges two or more LeRobot datasets into a single dataset for training or ablation.
Source datasets are read locally (no hub download required).

Examples
--------
# Merge all four weight conditions into one training dataset
lerobot-aggregate-datasets \\
    --src_repo_ids="[ecappiell/hpi_boxes_w1g, ecappiell/hpi_boxes_w50g, ecappiell/hpi_boxes_w100g, ecappiell/hpi_boxes_w200g]" \\
    --dst_repo_id=ecappiell/hpi_boxes_all

# Ablation: heavy-only subset
lerobot-aggregate-datasets \\
    --src_repo_ids="[ecappiell/hpi_boxes_w100g, ecappiell/hpi_boxes_w200g]" \\
    --dst_repo_id=ecappiell/hpi_boxes_heavy
"""

import logging
from dataclasses import dataclass, field
from pathlib import Path
from pprint import pformat

import draccus

from lerobot.datasets.aggregate import aggregate_datasets
from lerobot.utils.utils import init_logging

logger = logging.getLogger(__name__)


@dataclass
class AggregateConfig:
    # Source dataset repo_ids (must already exist locally or on Hub).
    src_repo_ids: list[str] = field(default_factory=list)
    # Destination repo_id for the merged dataset.
    dst_repo_id: str = ""
    # Optional local root directories for source datasets (one per src_repo_id).
    # When None, LeRobot resolves from HF_LEROBOT_HOME.
    src_roots: list[str] | None = None
    # Local root for the destination dataset.
    dst_root: str | None = None

    def __post_init__(self):
        if not self.src_repo_ids:
            raise ValueError("--src_repo_ids must list at least two dataset repo_ids")
        if len(self.src_repo_ids) < 2:
            raise ValueError("Aggregation requires at least two source datasets")
        if not self.dst_repo_id:
            raise ValueError("--dst_repo_id is required")
        if self.src_roots is not None and len(self.src_roots) != len(self.src_repo_ids):
            raise ValueError("--src_roots must have the same length as --src_repo_ids")


@draccus.wrap()
def aggregate(cfg: AggregateConfig) -> None:
    init_logging()
    logger.info(pformat(cfg.__dict__))

    roots = [Path(r) for r in cfg.src_roots] if cfg.src_roots else None
    dst_root = Path(cfg.dst_root) if cfg.dst_root else None

    logger.info(
        "Aggregating %d datasets → %s",
        len(cfg.src_repo_ids),
        cfg.dst_repo_id,
    )
    for i, repo_id in enumerate(cfg.src_repo_ids):
        root_label = str(roots[i]) if roots else "HF_LEROBOT_HOME"
        logger.info("  [%d] %s  (%s)", i, repo_id, root_label)

    aggregate_datasets(
        repo_ids=cfg.src_repo_ids,
        aggr_repo_id=cfg.dst_repo_id,
        roots=roots,
        aggr_root=dst_root,
    )
    logger.info("Done → %s", cfg.dst_repo_id)


def main():
    aggregate()


if __name__ == "__main__":
    main()
