#!/usr/bin/env bash
# Keeps state/ on its own branch: `state.sh get` before a run, `state.sh save` after it.
set -euo pipefail
cd "$(dirname "$0")/../.."

as_bot() {
  git -c user.name="github-actions[bot]" \
    -c user.email="41898282+github-actions[bot]@users.noreply.github.com" "$@"
}

get() {
  local code=0
  git ls-remote --exit-code --heads origin refs/heads/state > /dev/null || code=$?
  case $code in
    0) git fetch --quiet --depth 1 origin refs/heads/state:refs/heads/state ;;
    2) # no such branch: the very first run, so start one from an empty folder
      git branch state "$(as_bot commit-tree -m "Start" "$(git hash-object -t tree /dev/null)")"
      ;;
    *) # unreachable; starting from nothing here would lose the record
      echo "couldn't check for saved state (git exit code $code)" >&2
      exit 1
      ;;
  esac
  rm -rf state
  git worktree add --quiet state state
}

save() {
  as_bot -C state add -A -- . ':!*.tmp'
  if git -C state diff --cached --quiet; then
    return
  fi
  as_bot -C state commit --quiet -m "Paper run $(date -u +%Y-%m-%dT%H:%MZ)"
  for wait in 2 10 30; do
    git push --quiet origin state && return
    sleep "$wait"
  done
  git push origin state
}

"$1"
