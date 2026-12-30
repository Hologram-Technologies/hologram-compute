#!/bin/sh
# One bench run in a browser started as a visitor starts it (no test driver attached), which posts its figures
# to the server: sh direct.sh <browser executable> <port> <interp|jit> <server log>. Prints the RESULT line.
# Playwright's own Firefox runs WebAssembly on its baseline compiler only; a stock Firefox is measured this way.
set -eu
exe="$1"; port="$2"; mode="$3"; log="$4"
profile=$(mktemp -d)
printf 'user_pref("browser.shell.checkDefaultBrowser", false);\nuser_pref("datareporting.policy.dataSubmissionEnabled", false);\nuser_pref("toolkit.telemetry.reportingpolicy.firstRun", false);\nuser_pref("browser.aboutwelcome.enabled", false);\n' > "$profile/user.js"
before=$(grep -c RESULT "$log" || true)
"$exe" -headless -no-remote -profile "$profile" "http://127.0.0.1:$port/bench.html?mode=$mode&n=${N:-5}&report=1" >/dev/null 2>&1 &
pid=$!
for i in $(seq 1 720); do [ "$(grep -c RESULT "$log" || true)" -gt "$before" ] && break; sleep 5; done
kill "$pid" 2>/dev/null || true
grep RESULT "$log" | tail -1
