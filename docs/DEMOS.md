# Manipulation Demo Gallery

[Back to README](../README.md) · [Autonomous GUI Agent Guide](GUI_HARNESS.md) · [Demo Metadata (JSON)](validation/demos.json)

Watch **GLM-4.6V** operate the live **AnyRUA** cockpit using only what it sees on screen. The model controls the robot with mouse clicks, drags, and typed SRL commands.

![Manipulation demos across LIBERO, RoboDojo, and RoboTwin 2.0](../assets/demos/showcase-15.jpg)

Download the full recordings from the [`v0.1.0` GitHub Release](https://github.com/fiue762/AnyRUA/releases/tag/v0.1.0) (`AnyRUA-demos-v0.1.0-libero.zip`, `AnyRUA-demos-v0.1.0-robotwin.zip`, `AnyRUA-demos-v0.1.0-robodojo-part1.zip`, `AnyRUA-demos-v0.1.0-robodojo-part2.zip`), or watch them directly on the [AnyRUA Project Page](https://fiue762.github.io/AnyRUA/#gallery). Each video shows the cursor at native speed in 1536×864 H.264 at 20 FPS, with no cuts or subtitles.

Each video has its own folder with a final screenshot and `metadata.json`. Every archive also includes `demos.json` and `SHA256SUMS.txt` for all videos and screenshots.

## LIBERO (MuJoCo · Single Franka Arm)

| Task | Goal | Duration | Release Clip |
| --- | --- | ---: | --- |
| `libero_spatial:9` | Pick up the black bowl on the wooden cabinet and place it on the plate. | 01:11 | `libero-cabinet-bowl-to-plate.mp4` ([preview GIF](../assets/demos/libero-ls9.gif)) |
| `libero_spatial:5` | Pick up the black bowl on the ramekin and place it on the plate. | 02:13 | `libero-ramekin-bowl-to-plate.mp4` |
| `libero_goal:1` | Put the bowl on the stove. | 02:02 | `libero-bowl-to-stove.mp4` |
| `libero_spatial:2` | Pick up the black bowl from the center of the table and place it on the plate. | 02:32 | `libero-center-bowl-to-plate.mp4` |
| `libero_90:33` | Close the microwave. | 02:02 | `libero-close-microwave.mp4` |

## RoboDojo (Isaac Sim · Dual-Arm Cluttered Tabletop)

| Task | Goal | Duration | Release Clip |
| --- | --- | ---: | --- |
| `general_pickup` (seed 2) | Pick up the conch shell by 10 cm. | 01:42 | `robodojo-pickup-conch-shell.mp4` ([preview GIF](../assets/demos/robodojo-conch.gif)) |
| `general_pickup` (seed 0) | Pick up the mint green scissors by 10 cm. | 01:56 | `robodojo-pickup-mint-scissors.mp4` |
| `general_pickup` (seed 8) | Pick up the paint roller with yellow stripes by 10 cm. | 02:27 | `robodojo-pickup-paint-roller.mp4` |
| `general_pickup` (seed 1) | Pick up the lavender plastic shovel by 10 cm. | 02:44 | `robodojo-pickup-lavender-shovel.mp4` |
| `general_pickup` (seed 6) | Pick up the noodle cup by 10 cm. | 02:19 | `robodojo-pickup-noodle-cup.mp4` |

## RoboTwin 2.0 (SAPIEN · Dual-Arm Pick, Place & Contact)

| Task | Goal | Duration | Release Clip |
| --- | --- | ---: | --- |
| `place_empty_cup` | Place the empty cup. | 01:51 | `robotwin-place-empty-cup.mp4` ([preview GIF](../assets/demos/robotwin-cup.gif)) |
| `move_playingcard_away` | Move the playing card away. | 02:15 | `robotwin-move-playingcard-away.mp4` |
| `click_bell` | Press the bell on the table. | 01:18 | `robotwin-click-bell.mp4` |
| `press_stapler` | Press the stapler. | 02:16 | `robotwin-press-stapler.mp4` |
| `click_alarmclock` | Press the button on the alarm clock. | 01:42 | `robotwin-click-alarmclock.mp4` |
