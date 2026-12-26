#!/usr/bin/env bash
# Deploy's gate (.github/workflows/deploy.yml): exits 0 once the Web workflow has passed on the
# commit, waiting for a run that is still going, and 1 if it failed or there is none.
#
# web.yml has path filters, so a commit that changes only docs has no run of its own. A run
# counts if it was on this commit or an ancestor and none of the files web.yml's paths name
# differ between the two; the paths are read from web.yml. The newest finished run that counts
# decides: when a branch passed and main was fast-forwarded to it, main's own run of the same
# commit isn't waited for. Pull request runs don't count: they test a merge, not the commit.
#
# To try it (it only reads): GITHUB_REPOSITORY=owner/name .github/scripts/web-passed.sh [commit]
set -euo pipefail

appear=120    # seconds for a run to show up: Deploy may start just before the push's Web run exists
finish=960    # seconds for it to finish: the longest of 100 took 745

fail() { echo "::error::$1"; exit 1; }

commit=$(git rev-parse "${1:-HEAD}^{commit}")
by_hand="Start it by hand (Actions, Web, Run workflow) and run Deploy again."

# The entries of web.yml's push paths, as git pathspecs with the same ** globs.
mapfile -t paths < <(git show "$commit:.github/workflows/web.yml" |
  sed -nE "/^  push:/,/^  pull_request:/s/^ +- [\"']?([^\"']+)[\"']?\$/:(glob)\1/p")
((${#paths[@]})) || fail "No push paths found in web.yml: has its layout changed? .github/scripts/web-passed.sh reads them."

counts() {
  git merge-base --is-ancestor "$1" "$commit" 2>/dev/null && git diff --quiet "$1" "$commit" -- "${paths[@]}"
}

while :; do
  result="" result_url="" going=""
  if runs=$(gh api "repos/$GITHUB_REPOSITORY/actions/workflows/web.yml/runs?per_page=100" --jq \
      '.workflow_runs[] | select(.event != "pull_request") | [.head_sha, .status, .conclusion // "-", .html_url] | @tsv'); then
    while IFS=$'\t' read -r sha status conclusion url; do   # newest first
      counts "$sha" || continue
      if [ "$status" != completed ]; then
        going=$url
      elif [ -z "$result" ]; then
        result=$conclusion result_url=$url
      fi
    done <<< "$runs"

    if [ "$result" = success ]; then
      echo "Web passed on what ${commit::7} deploys: $result_url"
      exit 0
    elif [ -z "$going" ] && [ -n "$result" ]; then
      fail "Web did not pass on what ${commit::7} deploys ($result): $result_url"
    elif [ -z "$going" ] && ((SECONDS >= appear)); then
      fail "No Web run covers ${commit::7}: files that Web tests have changed since its last run. $by_hand"
    fi
  fi
  ((SECONDS < finish)) || fail "Web had not finished on ${commit::7} after $((finish / 60)) minutes: ${going:-GitHub did not answer}. Run Deploy again once it has passed."
  echo "Waiting for Web: ${going:-no run yet}"
  sleep 20
done
