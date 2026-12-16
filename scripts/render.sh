#!/bin/sh
set -eu
exec sh "$(dirname "$0")/../vendor/gnn_research/render.sh"
