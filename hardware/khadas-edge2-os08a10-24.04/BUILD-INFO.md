# Candidate kernel build

- Source: Khadas Linux `khadas-edges-linux-6.1-v1.7.5-release`, commit `5a5b6ef49`
- Architecture/toolchain: arm64, `aarch64-linux-gnu-gcc`
- Kernel config: copied from the board's `/boot/config-6.1.118`; `CONFIG_VIDEO_OS08A10=y`
- Kernel release: 6.1.118
- Candidate files: `candidate/Image-os08a10-1080p60-autodefault`, `candidate/rk3588s-khadas-edge2.dtb`, and the exact build config. The earlier `Image-os08a10-1080p60` artifact is retained for comparison.
- DTB verification: byte-identical to `/boot/dtb/rockchip/rk3588s-khadas-edge2.dtb` on the board.
- Kernel Image SHA-256: `00bf6d0f853a788ba9cffe109333fb88cb04040f3bd6eb585eed6bb4c9d8b734`
- DTB SHA-256: `649676cc2354e5908bb41b9cfb844aef2f2ae5348fd67bc00065b2f481d966e7`

The current image is installed as `/boot/Image-os08a10-1080p60-autodefault`. The extlinux menu defaults to it after 10 seconds; stock remains selectable and `/boot/Image` is unchanged. The two-lane sensor mode order makes 1920x1080@60 the driver default while retaining 3840x2160@30 as another mode. Boot validation showed 1920x1080 at the sensor, CIF, and ISP defaults without manual format commands. A 600-frame NV12 ISP capture measured 60.02 fps with `ErrCnt:0`. The build used the host cross-compiler; it emitted linker `.ARM.attributes` warnings but completed and produced a valid arm64 `Image`.
