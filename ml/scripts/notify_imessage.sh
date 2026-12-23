#!/usr/bin/env bash
set -euo pipefail
HANDLE="${VOICELOCK_IMESSAGE_HANDLE:-mgechev@icloud.com}"
MSG="${1:?Usage: notify_imessage.sh <message>}"
osascript - "$HANDLE" "$MSG" <<'APPLESCRIPT'
on run argv
    set targetHandle to item 1 of argv
    set msgText to item 2 of argv
    tell application "Messages"
        set targetService to 1st service whose service type = iMessage
        set targetBuddy to participant targetHandle of targetService
        send msgText to targetBuddy
    end tell
end run
APPLESCRIPT
