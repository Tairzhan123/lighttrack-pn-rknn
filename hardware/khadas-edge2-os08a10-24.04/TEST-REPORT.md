# Edge2 OS08A10 1080p60 test report

Date: 2026-11-24

## Board and boot setup

- Khadas Edge2 V12 / RK3588, Ubuntu 24.04.3 LTS, Fenix 1.7.5.
- Sensor: OS08A10 (`OV530841`) at I2C `4-0036`, connected to CAM2 using two MIPI lanes.
- Running test kernel: Linux 6.1.118 `#3`, image `/boot/Image-os08a10-1080p60-autodefault`.
- `/boot/extlinux/extlinux.conf` shows a 10-second selection menu and defaults to the test kernel. Stock remains selectable as the `Default` entry and boots `/boot/Image`. Previous test menu backup: `/boot/extlinux/extlinux.conf.pre-auto1080p60`; original pre-menu config: `/boot/extlinux/extlinux.conf.pre-os08a10-menu`.
- The autodefault image SHA-256 is `00bf6d0f853a788ba9cffe109333fb88cb04040f3bd6eb585eed6bb4c9d8b734`. Its DTB is byte-identical to the installed Edge2 DTB.

## Driver changes

The candidate adds 1920x1080@60 sensor register tables/mode descriptions for two- and four-lane configurations. It also removes a global `supported_modes` pointer shared between sensor instances and stores the selected mode table per device. With multiple possible camera endpoints, the old global pointer could be overwritten by an absent endpoint and leave CAM2 using an incorrect lane-mode table. For the two-lane configuration, the mode table now puts 1920x1080@60 first, so the driver defaults to that mode while retaining 3840x2160@30.

## Capture results

- `/dev/video33` was configured for 1920x1080 NV12.
- The board's `/etc/iqfiles/os08a10_default_default.json` is backed up as `/etc/iqfiles/os08a10_default_default.json.pre-1080p60`; `AecFrameRateMode` is set to fixed 60 (`isFpsFix: 1`, `FpsValue: 60`). The ISP service is active. Sensor vertical blanking is 78 lines.
- After changing the driver default and making the test kernel the boot default, the board was rebooted without selecting a menu entry or manually setting camera formats. Sensor subdevice, CIF raw node, and ISP mainpath came up at 1920x1080; ISP input reported 60 fps and `/dev/video33` defaulted to NV12.
- A 600-frame `/dev/video33` capture delivered 1920x1080 NV12 at 60.02 fps, with approximately 16.66 ms per frame. ISP status after capture showed 1200 interrupts and `ErrCnt:0`; its input was 1920x1080 SBGGR10 at 60 fps.
- A later black-image report was reproduced. Raw CIF data had varied 10-bit values, but ISP output luma was exactly zero while `lsc_v2` was enabled. The IQ file only has an LSC resolution entry for 3840x2160, and AIQ logs `can't find 1920x1080 in lscResName`. Disabling `lsc_v2.common.enable` made NV12 luma nonzero (sample min 75, max 201, mean 158.5); a controlled repeat with LSC re-enabled returned all-zero luma. The active IQ file is backed up with the LSC-enabled, fixed-60 version at `/etc/iqfiles/os08a10_default_default.json.pre-lsc-test`.
- With LSC disabled, `/dev/video33` continues to deliver 60.02 fps; a 120-frame run ended with `ErrCnt:0`. LSC remains disabled until suitable 1080p calibration is added; the image may lack lens-shading correction.
- A separate raw RKCIF capture also delivered 1920x1080 RAW10 at 60.02 fps for 120 frames.

This confirms the CAM2 two-lane sensor, CSI, ISP and 1080p60 capture path work together on this board. The timed ISP run was 10 seconds; longer-duration and repeated reboot/stream-cycle endurance testing remains useful.

## Recovery

- To boot the stock kernel, select `Stock Ubuntu kernel (6.1.118)` in the boot menu. It remains available while the test kernel is the timeout default.
- Restore the previous menu/default with `sudo cp /boot/extlinux/extlinux.conf.pre-auto1080p60 /boot/extlinux/extlinux.conf`; restore the original no-menu config with `sudo cp /boot/extlinux/extlinux.conf.pre-os08a10-menu /boot/extlinux/extlinux.conf`.
- Restore the original ISP tuning and restart the daemon with `sudo cp /etc/iqfiles/os08a10_default_default.json.pre-1080p60 /etc/iqfiles/os08a10_default_default.json && sudo systemctl restart rockchip-isp`.
