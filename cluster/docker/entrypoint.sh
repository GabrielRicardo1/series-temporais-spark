#!/bin/bash
set -euo pipefail

# SPARK_NO_DAEMONIZE keeps each daemon in the foreground, so it is the container's main process
case "${1:-}" in
  master)  exec start-master.sh ;;
  worker)  exec start-worker.sh "spark://${SPARK_MASTER_HOST}:${SPARK_MASTER_PORT}" ;;
  history) exec start-history-server.sh ;;
  *)       exec "$@" ;;
esac
