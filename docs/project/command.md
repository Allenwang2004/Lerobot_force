lerobot-record \
    --robot.type=so101_follower --robot.port=/dev/ttyACM0 --robot.id=my_arm_001 \
    --robot.cameras='{"top": {"type": "opencv", "index_or_path": "/dev/video2", "fps": 30, "width": 640, "height": 480, "fourcc": "MJPG"}, "corner": {"type": "opencv", "index_or_path": "/dev/video0", "fps": 30, "width": 640, "height": 480, "fourcc": "MJPG"}}' \
    --teleop.type=so101_leader --teleop.port=/dev/ttyACM1 --teleop.id=leader \
    --enable_torque_estimator=true --estimation_method=lpf \
    --dataset.repo_id=ecappiell/whiteboard_wiping \
    --dataset.root=~/datasets/hpi_experiment/whiteboard_wiping \
    --dataset.fps=30 --dataset.episode_time_s=60 --dataset.reset_time_s=60 \
    --dataset.num_episodes=5 \
    --dataset.single_task="Pick the box and place it at the target location w:1g ang:top" \
    --dataset.tags='["hpi-boxes", "w:1g", "ang:top", "standard", "so101"]' \
    --dataset.push_to_hub=false \
    --display_data=true

lerobot-record \
    ... (same hardware flags) ... \
    --dataset.repo_id=ecappiell/hpi_boxes_w1g \
    --dataset.root=~/datasets/hpi_experiment/hpi_boxes_w1g \
    --dataset.num_episodes=5 \
    --dataset.single_task="Pick the box and place it at the target location w:1g ang:front" \
    --dataset.tags='["hpi-boxes", "w:1g", "ang:front", "standard", "so101"]' \
    --dataset.push_to_hub=false --resume=true
