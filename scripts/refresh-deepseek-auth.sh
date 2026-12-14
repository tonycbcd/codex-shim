#!/usr/bin/env bash
# Compatibility entry point for installed cron jobs. Do not export browser secrets.
set -euo pipefail
echo 'DeepSeek Web now uses Firefox directly; credential copying is disabled. Remove the old refresh cron job.'
