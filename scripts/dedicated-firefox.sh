#!/bin/sh
set -eu
umask 077
[ "$(id -u)" != 0 ]
[ ! -L "$HOME" ] && [ ! -L "$HOME/profile" ] || exit 1
mkdir -p "$HOME/profile"
for dir in "$HOME" "$HOME/profile"; do
    [ "$(stat -c '%u:%a' "$dir")" = "$(id -u):700" ] || exit 1
done
exec firefox --no-remote --new-instance --profile "$HOME/profile" --remote-debugging-port "$1" about:blank
