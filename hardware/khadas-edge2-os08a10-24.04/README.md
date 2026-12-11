# Khadas Edge2 OS08A10 1080p60 driver work

Target board: Khadas Edge2 V12 (RK3588), Ubuntu 24.04.5, Khadas Fenix 1.7.5, kernel 6.1.118. The OS08A10 is on CAM2/I2C `4-0036`, configured for two MIPI data lanes. `/dev/video33` is the RKISP main-path node.

## Patch

`0001-os08a10-add-1080p60-modes-2-and-4-lane.patch` adds 1920x1080@60 mode descriptions and sensor register tables for the driver's two- and four-lane configurations. The two-lane table adapts the prior 1080p60 register sequence by setting the sensor lane-count register (`0x3012`) for two lanes. The two-lane entry is the relevant candidate for this board's CAM2 connection.

The patch applies to Khadas Linux tag `khadas-edges-linux-6.1-v1.7.5-release` (commit `5a5b6ef49`). It adds 1920x1080@60 modes, fixes a per-device mode-table pointer bug, and makes 1080p60 the first/default mode for the two-lane sensor used on CAM2. The patched kernel boots by default, and the ISP tuning is fixed to 60 fps. The IQ file's LSC correction is disabled because it has no 1080p calibration; leaving it enabled made ISP luma all-zero. After reboot and with LSC disabled, `/dev/video33` delivered 1920x1080 frames at 60.02 fps with nonzero luma and zero ISP errors. See [BUILD-INFO.md](BUILD-INFO.md) for hashes and [TEST-REPORT.md](TEST-REPORT.md) for test details and recovery.

## Install strategy

The sensor driver is built into the board's kernel (`CONFIG_VIDEO_OS08A10=y`). A separate test module can detect the sensor, but replacing a built-in Rockchip camera subdevice live leaves stale CSI async-notifier state and does not provide a valid end-to-end test. The candidate image and matching DTB are in `candidate/`.

On the board, `/boot/extlinux/extlinux.conf` presents a 10-second menu and defaults to `OS08A10 1080p60 test kernel`, which boots `/boot/Image-os08a10-1080p60-autodefault`. Stock remains selectable as `Stock Ubuntu kernel (6.1.118)` and is preserved at `/boot/Image`. The previous menu config is backed up as `/boot/extlinux/extlinux.conf.pre-auto1080p60`; the earlier pre-menu config is `/boot/extlinux/extlinux.conf.pre-os08a10-menu`. To recover, select the stock entry or restore a config backup. The original camera IQ file is backed up as `/etc/iqfiles/os08a10_default_default.json.pre-1080p60`.

## Older artifact

`0001-os08a10-add-1080p60-mode.patch` is an earlier 4-lane-only patch from prior work. Use the `modes-2-and-4-lane` patch for this Ubuntu 24.04 / kernel 6.1.118 board.
