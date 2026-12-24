#!/bin/bash
# Install the weather recorder as a background service on a Mac that stays on.
#
#   curl -fsSL https://raw.githubusercontent.com/GabuHruby/kalshi-trader/main/deploy/setup_recorder_mac.sh | bash
#
# Everything goes in ~/kalshi-recorder plus one launchd file. No sudo needed.
# Run it again to update the code; recordings are kept.
# To remove the service: bash ~/kalshi-recorder/deploy/setup_recorder_mac.sh uninstall
set -euo pipefail

main() {
    REPO=GabuHruby/kalshi-trader
    DIR=$HOME/kalshi-recorder
    LABEL=com.kalshi-trader.recorder
    PLIST=$HOME/Library/LaunchAgents/$LABEL.plist
    DOMAIN=gui/$(id -u)

    [ "$(uname)" = Darwin ] || fail "this script is for macOS; use setup_recorder.sh on Ubuntu"

    if [ "${1:-}" = uninstall ]; then
        launchctl bootout "$DOMAIN/$LABEL" 2>/dev/null || true
        rm -f "$PLIST"
        echo "Recorder removed. Your recordings are still in $DIR/data/live"
        return
    fi

    curl -fsS --max-time 15 -o /dev/null \
        https://api.elections.kalshi.com/trade-api/v2/exchange/status ||
        fail "this Mac cannot reach Kalshi's public API (check the network or VPN)"

    echo "Downloading the code to $DIR"
    mkdir -p "$DIR/data/live" "$HOME/Library/LaunchAgents"
    curl -fsSL "https://codeload.github.com/$REPO/tar.gz/refs/heads/main" |
        tar -xz -C "$DIR" --strip-components=1
    cd "$DIR"

    [ -x .venv/bin/python ] || make_venv
    echo "Installing Python packages"
    .venv/bin/python -m pip install -q --disable-pip-version-check -e .

    write_plist
    launchctl bootout "$DOMAIN/$LABEL" 2>/dev/null || true
    sleep 2 # a job that is still stopping cannot be loaded again
    touch data/.setup_started
    launchctl bootstrap "$DOMAIN" "$PLIST" ||
        fail "could not start the service; run this from Terminal while logged in on the Mac itself"

    echo "Started. Waiting for the first data"
    for _ in $(seq 30); do
        sleep 2
        if [ -n "$(find data/live -name 'weather-*.gz' -newer data/.setup_started -size +0 2>/dev/null)" ]; then
            echo "Recording works. Files are in $DIR/data/live"
            return
        fi
    done
    tail -n 20 data/recorder.log 2>/dev/null || true
    fail "no data after a minute; the log above is from $DIR/data/recorder.log"
}

fail() {
    echo "Error: $*" >&2
    exit 1
}

# Use Python 3.11 or newer if the Mac has it. Otherwise fetch a private copy
# with uv, inside the project folder.
make_venv() {
    local py
    for py in python3.14 python3.13 python3.12 python3.11 python3; do
        # Without Apple's developer tools, /usr/bin/python3 only opens an install prompt.
        [ "$(command -v $py)" = /usr/bin/python3 ] && continue
        if "$py" -c 'import sys; sys.exit(sys.version_info < (3, 11))' 2>/dev/null; then
            "$py" -m venv .venv
            return
        fi
    done
    echo "No Python 3.11+ found, so downloading a private copy"
    curl -LsSf https://astral.sh/uv/install.sh |
        env UV_INSTALL_DIR="$DIR/.uv" UV_NO_MODIFY_PATH=1 sh
    UV_PYTHON_INSTALL_DIR="$DIR/.uv/python" .uv/uv venv --seed --python 3.13 .venv
}

# RunAtLoad starts it at login and KeepAlive restarts it if it ever exits.
# caffeinate keeps the Mac awake for exactly as long as the recorder runs: the
# shell's process id ($$) becomes the recorder's own after exec.
write_plist() {
    cat >"$PLIST" <<PLIST
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>Label</key><string>$LABEL</string>
    <key>WorkingDirectory</key><string>$DIR</string>
    <key>ProgramArguments</key>
    <array>
        <string>/bin/sh</string>
        <string>-c</string>
        <string>/usr/bin/caffeinate -is -w \$\$ &amp; exec .venv/bin/python scripts/record_weather.py --out data/live</string>
    </array>
    <key>RunAtLoad</key><true/>
    <key>KeepAlive</key><true/>
    <key>ProcessType</key><string>Interactive</string>
    <key>StandardOutPath</key><string>$DIR/data/recorder.log</string>
    <key>StandardErrorPath</key><string>$DIR/data/recorder.log</string>
</dict>
</plist>
PLIST
}

main "$@"
