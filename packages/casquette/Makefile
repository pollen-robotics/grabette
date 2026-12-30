.PHONY: install-rpi enable-i2c install-ntp install-systemd install-poweroff install-webcam ensure-ble-only check help

# This package is a uv workspace member; the environment uv actually uses
# lives at the workspace ROOT, not here. All venv ops target that root.
WORKSPACE_ROOT := $(abspath $(CURDIR)/../..)

# The services run as whoever owns the checkout (it owns the venv too), so no
# recipe hardcodes a username. Override with `make SERVICE_USER=<name> ...`.
SERVICE_USER ?= $(shell stat -c %U $(WORKSPACE_ROOT))

help:
	@echo "Targets:"
	@echo "  install-rpi       One-shot bring-up: apt deps + I2C enable + venv + sync + verify"
	@echo "  enable-i2c        Enable hardware I2C bus 1 (GPIO 2/3) via raspi-config nonint"
	@echo "  install-ntp       Pin NTP to the grabettes' time service (casquette <-> grabette sync)"
	@echo "  install-systemd   Install + enable casquette.service and casquette-bluetooth.service"
	@echo "  install-poweroff  Allow the service user to power off the Pi from the dashboard"
	@echo "  install-webcam    USB webcam mode: uvc-gadget + units + dwc2 overlay (casquette-mode)"
	@echo "  ensure-ble-only   Force BlueZ into BLE-only mode (ControllerMode = le)"
	@echo "  check             Run scripts/check_hardware.py against current install"
	@echo ""
	@echo "Prereqs before 'install-rpi':"
	@echo "  - uv installed (https://docs.astral.sh/uv/)"
	@echo "  - the grabette monorepo cloned on this device (any path; install-systemd"
	@echo "    patches the unit to this device's workspace root automatically)"

# One-shot bring-up for a fresh Raspberry Pi (Bookworm or Trixie).
# Mirrors grabette/Makefile's install-rpi but for casquette's lighter stack
# (no OAK-D, no Gradio, no scipy). Idempotent — safe to re-run.
install-rpi: enable-i2c install-ntp
	@command -v uv >/dev/null || { echo "Install uv first: https://docs.astral.sh/uv/"; exit 1; }
	sudo apt update
	sudo apt install -y python3-libcamera python3-picamera2 libcap-dev ffmpeg i2c-tools git-lfs
	cd $(WORKSPACE_ROOT) && rm -rf .venv \
	  && uv venv --python /usr/bin/python3 --system-site-packages \
	  && uv sync --package casquette --extra rpi
	@echo "--- verifying imports ---"
	@$(WORKSPACE_ROOT)/.venv/bin/python -c "import picamera2, numpy, adafruit_extended_bus; print('all imports OK')"
	@echo "--- pyvenv.cfg ---"
	@grep -E "home|version_info|system-site" $(WORKSPACE_ROOT)/.venv/pyvenv.cfg
	@echo
	@echo "Done. Plug the BMI088 into the HAT's I2C port (GPIO 2/3) and run 'make check'."
	@echo "Then 'uv run --package casquette python -m casquette' to start the daemon, or 'make install-systemd' for boot-time start."

# Enable hardware I2C bus 1 (GPIO 2/3) — the conventional Pi I2C bus where
# the HAT exposes its 'I2C' port. raspi-config handles both /boot/config.txt
# (Bullseye) and /boot/firmware/config.txt (Bookworm+) and triggers the
# i2c-dev module on next boot. A reboot is required for /dev/i2c-1 to appear.
enable-i2c:
	@if [ ! -e /dev/i2c-1 ]; then \
		echo "Enabling hardware I2C bus 1 via raspi-config..."; \
		sudo raspi-config nonint do_i2c 0; \
		echo ""; \
		echo "*** REBOOT REQUIRED — /dev/i2c-1 will appear after next boot. ***"; \
	else \
		echo "I2C bus 1 already enabled (/dev/i2c-1 present)."; \
	fi

# Same NTP drop-in as the grabettes (one file, ../grabette/config): the
# casquette's video is matched to the grabettes' poses through each device's
# wall clock, so a clock offset between them shifts the cube in time. On the
# default pool servers it moved by ~55 ms between two sessions of 2026-12-17.
install-ntp:
	sudo mkdir -p /etc/systemd/timesyncd.conf.d
	sudo install -m 0644 -o root -g root ../grabette/config/timesyncd-grabette.conf \
	  /etc/systemd/timesyncd.conf.d/grabette.conf
	sudo systemctl restart systemd-timesyncd
	@echo "Installed NTP drop-in. timesync status:"
	@timedatectl timesync-status 2>/dev/null | grep -Ei 'Server|Offset' || true

# Force BlueZ into BLE-only mode so the bluetooth WiFi service advertises cleanly
ensure-ble-only:
	@CONF=/etc/bluetooth/main.conf; \
	sudo grep -q '^\[General\]' "$$CONF" || echo '[General]' | sudo tee -a "$$CONF" >/dev/null; \
	if sudo grep -qE '^[[:space:]]*#?[[:space:]]*ControllerMode' "$$CONF"; then \
	  sudo sed -i -E 's|^[[:space:]]*#?[[:space:]]*ControllerMode.*|ControllerMode = le|' "$$CONF"; \
	else \
	  sudo sed -i '/^\[General\]/a ControllerMode = le' "$$CONF"; \
	fi
	sudo systemctl restart bluetooth
	@echo "BlueZ set to BLE-only (ControllerMode = le)"

# Install both casquette services. Run after install-rpi has verified the
# venv builds. The bluetooth service needs root (BlueZ DBus access); the
# main service runs as $(SERVICE_USER).
install-systemd: ensure-ble-only
	@# Patch the units' hardcoded path and User= to this device's workspace root
	@# (where the venv lives) so boot-time start uses the right interpreter.
	sed -e 's#/home/rasp/Project/Repo/casquette#$(WORKSPACE_ROOT)#g' -e 's#^User=rasp$$#User=$(SERVICE_USER)#' systemd/casquette.service \
	  | sudo tee /etc/systemd/system/casquette.service >/dev/null
	sed -e 's#/home/rasp/Project/Repo/casquette#$(WORKSPACE_ROOT)#g' -e 's#^User=rasp$$#User=$(SERVICE_USER)#' systemd/casquette-bluetooth.service \
	  | sudo tee /etc/systemd/system/casquette-bluetooth.service >/dev/null
	@# Per-device config read by the unit (EnvironmentFile=-/etc/casquette/env).
	@# Seeded with commented examples only when missing: never overwrites edits.
	@if [ ! -f /etc/casquette/env ]; then \
		sudo mkdir -p /etc/casquette; \
		printf '%s\n' \
		  '# /etc/casquette/env - per-device config, read by casquette.service.' \
		  '# Uncomment and edit, then: sudo systemctl restart casquette' \
		  '#CASQUETTE_RELAY_URL=https://pollen-robotics-grabette-fleet.hf.space' \
		  '#CASQUETTE_DEVICE_NAME=casquette-1' \
		  '#HF_OAUTH_CLIENT_ID=' \
		  | sudo tee /etc/casquette/env >/dev/null; \
		echo "Created /etc/casquette/env (all settings commented out)"; \
	fi
	sudo systemctl daemon-reload
	sudo systemctl enable --now casquette
	sudo systemctl enable --now casquette-bluetooth
	@echo "Logs:"
	@echo "  journalctl -u casquette -f"
	@echo "  journalctl -u casquette-bluetooth -f"

# Lets the dashboard's Power off button shut the Pi down: exactly
# `systemctl poweroff`, nothing else, without a password. Same as grabette's.
install-poweroff:
	@tmp=$$(mktemp); \
	echo '$(SERVICE_USER) ALL=(root) NOPASSWD: /usr/bin/systemctl poweroff' > $$tmp; \
	if sudo visudo -cf $$tmp; then \
		sudo install -m 0440 -o root -g root $$tmp /etc/sudoers.d/casquette-poweroff; \
		echo "Installed /etc/sudoers.d/casquette-poweroff"; \
	else \
		echo "sudoers syntax check failed, aborting"; rm -f $$tmp; exit 1; \
	fi; \
	rm -f $$tmp

# USB webcam mode (`casquette-mode webcam`, or the dashboard's switch): the Pi
# becomes a plain UVC webcam on its "USB" data port. Builds uvc-gadget, the
# UVC userspace, with our patch (webcam/uvc-gadget.patch: 30 fps frame pacing,
# sensor mode + JPEG quality env overrides, JFIF colour). Same as GripetteOS.
# The pin is tied to the libcamera ABI apt installs: libcamera >= 0.8 (RPi
# trixie) needs 84c10c5 or later, <= 0.7 needs 9dd8eb8 or earlier, which the
# patch does not fit. Hence the apt update: on a device still on 0.7 it
# upgrades libcamera (picamera2 included) to 0.8.
# -j1: parallel C++ builds run the Pi Zero 2W out of memory. Takes a while.
# Reboot once afterwards if it added the dwc2 overlay to config.txt.
UVC_GADGET_COMMIT := 84c10c5ec828c70fabb40fd24f6699fe5c1037f1
CONFIG_TXT := /boot/firmware/config.txt
install-webcam:
	sudo apt update
	sudo apt install -y build-essential meson ninja-build pkg-config libcamera-dev libjpeg-dev git
	@pkg-config --atleast-version=0.8 libcamera \
	  || { echo "*** libcamera $$(pkg-config --modversion libcamera) < 0.8: run 'sudo apt full-upgrade' first ***"; exit 1; }
	rm -rf /tmp/uvc-gadget
	git clone https://gitlab.freedesktop.org/camera/uvc-gadget.git /tmp/uvc-gadget
	git -C /tmp/uvc-gadget checkout $(UVC_GADGET_COMMIT)
	git -C /tmp/uvc-gadget apply $(CURDIR)/webcam/uvc-gadget.patch
	meson setup /tmp/uvc-gadget/build /tmp/uvc-gadget -Dwerror=false
	ninja -j1 -C /tmp/uvc-gadget/build
	sudo meson install -C /tmp/uvc-gadget/build
	sudo ldconfig
	rm -rf /tmp/uvc-gadget
	sudo install -m 0755 webcam/casquette-mode webcam/casquette-usb-gadget /usr/local/bin/
	sudo install -m 0644 systemd/casquette-webcam.target systemd/casquette-usb-gadget.service \
	  systemd/casquette-uvc.service /etc/systemd/system/
	sudo systemctl daemon-reload
	@# Lets the dashboard's switch run exactly `casquette-mode webcam`.
	@tmp=$$(mktemp); \
	echo '$(SERVICE_USER) ALL=(root) NOPASSWD: /usr/local/bin/casquette-mode webcam' > $$tmp; \
	if sudo visudo -cf $$tmp; then \
		sudo install -m 0440 -o root -g root $$tmp /etc/sudoers.d/casquette-webcam; \
		echo "Installed /etc/sudoers.d/casquette-webcam"; \
	else \
		echo "sudoers syntax check failed, aborting"; rm -f $$tmp; exit 1; \
	fi; \
	rm -f $$tmp
	@# dwc2 in peripheral mode, under [all]: the USB data port becomes a device
	@# port (it can no longer host a keyboard or a dongle). Match peripheral
	@# exactly: stock config.txt has a dwc2 host line under [cm5].
	@if grep -q '^dtoverlay=dwc2,dr_mode=peripheral' $(CONFIG_TXT); then \
		echo "dwc2 overlay already in $(CONFIG_TXT)"; \
	else \
		printf '\n[all]\ndtoverlay=dwc2,dr_mode=peripheral\n' | sudo tee -a $(CONFIG_TXT) >/dev/null; \
		echo ""; \
		echo "*** REBOOT REQUIRED — dwc2 overlay added to $(CONFIG_TXT). ***"; \
	fi
	@echo "Switch: sudo casquette-mode webcam  (back: sudo casquette-mode normal, or reboot)"

check:
	@if [ ! -x $(WORKSPACE_ROOT)/.venv/bin/python ]; then \
		echo "No $(WORKSPACE_ROOT)/.venv/bin/python found. Run 'make install-rpi' first —"; \
		echo "the venv must be created with --system-site-packages so apt's"; \
		echo "picamera2 satisfies the dependency tree (otherwise uv tries to"; \
		echo "build python-prctl from PyPI, which needs libcap-dev)."; \
		exit 1; \
	fi
	$(WORKSPACE_ROOT)/.venv/bin/python scripts/check_hardware.py
