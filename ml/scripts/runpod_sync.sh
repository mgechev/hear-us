#!/usr/bin/env bash
# Sync ml/ code to a running RunPod training pod (excluding .venv, caches, exports).
set -euo pipefail

POD_IP="${1:?Usage: runpod_sync_and_train.sh <ip> <port> <ssh_key> <pod_id>}"
POD_PORT="${2:?Missing SSH port}"
SSH_KEY="${3:?Missing SSH key path}"
POD_ID="${4:?Missing Pod ID}"

SSH_OPTS=(
  -i "$SSH_KEY"
  -o "HostKeyAlias=runpod-${POD_ID}"
  -o StrictHostKeyChecking=accept-new
  -p "$POD_PORT"
)

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ML_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"

ssh "${SSH_OPTS[@]}" "root@${POD_IP}" "mkdir -p /workspace/voicelock/ml /workspace/hf-cache /workspace/data /workspace/runs"
tar -C "$ML_DIR" --exclude='.venv' --exclude='__pycache__' --exclude='.pytest_cache' --exclude='exports' --exclude='data' --exclude='checkpoints' --exclude='runs' -cf - . \
  | ssh "${SSH_OPTS[@]}" "root@${POD_IP}" "tar -C /workspace/voicelock/ml -xf -"

echo "Synced $ML_DIR -> root@${POD_IP}:/workspace/voicelock/ml"
