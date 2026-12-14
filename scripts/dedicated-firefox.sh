#!/bin/sh
set -eu
umask 077
[ "$#" -eq 0 ] || exit 2
: "${SHIM_DS_FIREFOX_HOME:?Set a private Firefox home}"
export HOME="$SHIM_DS_FIREFOX_HOME"
unset MOZ_MARIONETTE MOZ_REMOTE_AGENT
[ "$(id -u)" != 0 ]
[ ! -L "$HOME" ] && [ ! -L "$HOME/profile" ] || exit 1
mkdir -p "$HOME/profile"
for dir in "$HOME" "$HOME/profile"; do
    [ "$(stat -c '%u:%a' "$dir")" = "$(id -u):700" ] || exit 1
done
exec firefox --no-remote --new-instance --profile "$HOME/profile" https://chat.deepseek.com/
