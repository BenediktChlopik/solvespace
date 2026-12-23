#!/usr/bin/env bash
# Merges upstream SolveSpace (solvespace/solvespace, branch master) into the current branch of this
# fork, runs the AI tests on the result and pushes only if they pass.
#
#   - already up to date            -> nothing to do
#   - merge conflict                -> nothing is pushed, an issue lists the conflicting files
#   - merged, tests fail            -> the merge is pushed to a branch "sync/upstream-<sha>" and an
#                                      issue is opened; the main branch stays untouched
#   - merged, tests pass            -> pushed to the current branch (and the "ai-assistant" branch,
#                                      if that can be fast-forwarded)
# Environment: UPSTREAM_URL, UPSTREAM_BRANCH, SYNC_SKIP_TESTS=1, SYNC_DRY_RUN=1 (no pushes, no issues)
set -uo pipefail

UPSTREAM_URL="${UPSTREAM_URL:-https://github.com/solvespace/solvespace.git}"
UPSTREAM_BRANCH="${UPSTREAM_BRANCH:-master}"
BRANCH="$(git rev-parse --abbrev-ref HEAD)"
ISSUE_TITLE="Upstream sync needs attention"

say() { echo "[sync] $*"; }

issue() {   # issue "<body>"
    if [ "${SYNC_DRY_RUN:-0}" = "1" ] || ! command -v gh >/dev/null 2>&1 || [ -z "${GH_TOKEN:-}" ]; then
        say "ISSUE: $ISSUE_TITLE"; echo "$1"; return 0
    fi
    local n
    n="$(gh issue list --state open --search "\"$ISSUE_TITLE\" in:title" --json number --jq '.[0].number' 2>/dev/null || true)"
    if [ -n "$n" ]; then gh issue comment "$n" --body "$1" >/dev/null || true
    else gh issue create --title "$ISSUE_TITLE" --body "$1" >/dev/null || true; fi
}

close_issue() {
    [ "${SYNC_DRY_RUN:-0}" = "1" ] && return 0
    command -v gh >/dev/null 2>&1 && [ -n "${GH_TOKEN:-}" ] || return 0
    local n
    n="$(gh issue list --state open --search "\"$ISSUE_TITLE\" in:title" --json number --jq '.[0].number' 2>/dev/null || true)"
    [ -n "$n" ] && gh issue close "$n" --comment "The sync works again." >/dev/null || true
}

push() { if [ "${SYNC_DRY_RUN:-0}" = "1" ]; then say "(dry run) git push $*"; else git push "$@"; fi; }

git config user.name  >/dev/null 2>&1 || git config user.name  "github-actions[bot]"
git config user.email >/dev/null 2>&1 || git config user.email "41898282+github-actions[bot]@users.noreply.github.com"

git remote get-url upstream >/dev/null 2>&1 && git remote set-url upstream "$UPSTREAM_URL" || git remote add upstream "$UPSTREAM_URL"
git fetch --quiet upstream "$UPSTREAM_BRANCH" || { issue "Could not fetch \`$UPSTREAM_URL\` ($UPSTREAM_BRANCH)."; exit 1; }
UP="$(git rev-parse FETCH_HEAD)"

if git merge-base --is-ancestor "$UP" HEAD; then say "up to date with upstream ($UP)"; exit 0; fi

BEFORE="$(git rev-parse HEAD)"
say "merging upstream ${UP:0:10} into $BRANCH"
if ! git merge --no-edit -m "Merge upstream $UPSTREAM_BRANCH (${UP:0:10})" "$UP"; then
    files="$(git diff --name-only --diff-filter=U)"
    git merge --abort || git reset --hard "$BEFORE"
    issue "Merging upstream \`$UPSTREAM_BRANCH\` (${UP:0:10}) into \`$BRANCH\` conflicts in:

$(echo "$files" | sed 's/^/- /')

Nothing was pushed. Merge \`upstream/$UPSTREAM_BRANCH\` by hand and resolve these files. The fork keeps its hooks in upstream files very small; see README-AI.md."
    exit 1
fi

if [ "${SYNC_SKIP_TESTS:-0}" != "1" ]; then
    say "running the AI build and tests on the merged tree"
    if ! bash .github/scripts/ai-build-and-test.sh; then
        short="${UP:0:10}"
        push origin "HEAD:refs/heads/sync/upstream-$short" || say "could not push the sync branch"
        git reset --hard "$BEFORE" >/dev/null
        issue "Upstream \`$UPSTREAM_BRANCH\` (${short}) merges cleanly into \`$BRANCH\`, but the build or the AI tests fail on the result. The merge is on the branch \`sync/upstream-$short\`; \`$BRANCH\` was not changed. Check the failing step of the workflow run, fix it on that branch and merge it."
        exit 1
    fi
fi

if ! push origin "HEAD:$BRANCH"; then
    changed_wf="$(git diff --name-only "$BEFORE" HEAD -- .github/workflows | tr '\n' ' ')"
    issue "The merge of upstream (${UP:0:10}) is fine but could not be pushed to \`$BRANCH\`.${changed_wf:+ It changes workflow files ($changed_wf), which the default token may not push: add a repository secret \`SYNC_TOKEN\` (a personal access token with the \`workflow\` scope), or merge by hand.}"
    exit 1
fi
# keep the feature branch in step when it is just behind
if git ls-remote --exit-code --heads origin ai-assistant >/dev/null 2>&1 && [ "$BRANCH" != "ai-assistant" ]; then
    push origin "HEAD:ai-assistant" || say "ai-assistant was not fast-forwarded (it has its own commits)"
fi
close_issue
say "done"
