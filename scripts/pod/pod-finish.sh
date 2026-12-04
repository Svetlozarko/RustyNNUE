#!/bin/bash
# Terminate this pod from inside with its own RunPod credentials (RUNPOD_API_KEY and
# RUNPOD_POD_ID from the container environment), through the GraphQL API.
# Usage: pod-finish.sh [check]   (check: read-only query of this pod's status)
set -u
while IFS= read -r -d '' kv; do
  case "$kv" in RUNPOD_API_KEY=*|RUNPOD_POD_ID=*) export "$kv" ;; esac
done < /proc/1/environ
gql() { curl -s -m 30 -H 'Content-Type: application/json' -H "Authorization: Bearer $RUNPOD_API_KEY" -d "$1" https://api.runpod.io/graphql; }
if [ "${1:-}" = check ]; then
  gql '{"query":"query { pod(input: {podId: \"'"$RUNPOD_POD_ID"'\"}) { id desiredStatus } }"}'
  echo
  exit 0
fi
echo "$(date '+%F %T') terminating pod $RUNPOD_POD_ID" >> /root/gen/work/run.log
gql '{"query":"mutation { podTerminate(input: {podId: \"'"$RUNPOD_POD_ID"'\"}) }"}'
echo
