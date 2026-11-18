#!/bin/bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")"

while [[ $# -gt 0 ]]; do
    case $1 in
        --host|--port|--workers)
            option=$1
            value=${2:?"$option requires a value"}
            case $option in
                --host) export MCP_HOST="$value" ;;
                --port) export MCP_PORT="$value" ;;
                --workers) export MCP_WORKERS="$value" ;;
            esac
            shift 2
            ;;
        --help|-h)
            echo 'Usage: ./run.sh [--host HOST] [--port PORT] [--workers N]'
            exit 0
            ;;
        *)
            printf 'Unknown argument: %s\n' "$1" >&2
            exit 1
            ;;
    esac
done

exec python3 app/server.py
