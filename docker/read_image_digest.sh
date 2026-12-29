#!/usr/bin/env bash
# Read a public image's manifest digest and compressed size the way the platform does: anonymously.
# Pin the digest it prints, as `--policy-image=<repo>@<digest>`. The platform counts the size it
# prints against its 50 GB budget. When the tag names an index, the size is its linux/amd64 image's.
#
# Usage
#   docker/read_image_digest.sh <you>/<image>:<tag>          # a Docker Hub repository
#
# Needs curl and jq. The platform sees the same 401 or 404: the image is not public, or the name is
# wrong. Docker Hub limits anonymous reads per address and answers 429 over the limit. The script waits
# and reads again on a 429 or a 5xx, for about 15 minutes in total.
set -euo pipefail

ref="${1:?usage: $0 <you>/<image>:<tag>}"
repo="${ref%%:*}"
tag="${ref##*:}"
if [ "$repo" = "$ref" ]; then
  tag=latest
fi

headers=$(mktemp)
manifest=$(mktemp)
trap 'rm -f "$headers" "$manifest"' EXIT
waits=(30 60 120 240 480)  # seconds before each new read after a 429 or a 5xx

request_manifest() {  # <tag or digest>: one read into $manifest and $headers; prints the HTTP status
  local token
  # A token lives 5 minutes, shorter than the waits, so each read gets a new one.
  token=$(curl -fsS "https://auth.docker.io/token?service=registry.docker.io&scope=repository:${repo}:pull" | jq -r .token)
  curl -sS -o "$manifest" -D "$headers" -w '%{http_code}' \
    -H "Authorization: Bearer ${token}" \
    -H 'Accept: application/vnd.oci.image.index.v1+json' \
    -H 'Accept: application/vnd.docker.distribution.manifest.list.v2+json' \
    -H 'Accept: application/vnd.oci.image.manifest.v1+json' \
    -H 'Accept: application/vnd.docker.distribution.manifest.v2+json' \
    "https://registry-1.docker.io/v2/${repo}/manifests/$1"
}

fail_after_retries() {  # <status> <tag or digest>
  if [ "$1" = 429 ]; then
    echo "HTTP 429 for ${repo}:$2: Docker Hub limits anonymous reads from this address, and the limit did not clear" >&2
  else
    echo "HTTP $1 for ${repo}:$2: Docker Hub did not recover" >&2
  fi
  exit 1
}

read_manifest() {  # <tag or digest>: the manifest into $manifest, its headers into $headers
  local status attempt=0
  while :; do
    status=$(request_manifest "$1")
    if [ "$status" = 200 ]; then
      return
    fi
    if [ "$status" != 429 ] && [ "${status:0:1}" != 5 ]; then
      echo "HTTP ${status} for ${repo}:$1: the image is not public, or the name is wrong" >&2
      exit 1
    fi
    if [ "$attempt" -ge "${#waits[@]}" ]; then
      fail_after_retries "$status" "$1"
    fi
    echo "HTTP ${status} for ${repo}:$1: reading again in ${waits[$attempt]} s" >&2
    sleep "${waits[$attempt]}"
    attempt=$((attempt + 1))
  done
}

read_manifest "$tag"
digest=$(grep -i '^docker-content-digest:' "$headers" | tr -d '\r' | awk '{print $2}')
if jq -e '.manifests' "$manifest" > /dev/null; then
  amd64_digest=$(jq -r '[.manifests[] | select(.platform.os == "linux" and .platform.architecture == "amd64")][0].digest // empty' "$manifest")
  if [ -z "$amd64_digest" ]; then
    echo "${ref} names no linux/amd64 image" >&2
    exit 1
  fi
  read_manifest "$amd64_digest"
fi
bytes=$(jq '([.layers[].size] | add) + .config.size' "$manifest")
echo "digest            ${digest}"
echo "compressed_bytes  ${bytes}"
echo "compressed_gb     $(awk -v b="$bytes" 'BEGIN {printf "%.2f", b / 1e9}')"
