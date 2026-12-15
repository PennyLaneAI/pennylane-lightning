#!/usr/bin/env bash

# Exit immediately if a command exits with a non-zero status
set -e

# This script automates the creation of a release candidate branch for PennyLane-Lightning.
#
# Prerequisites:
# - Be on the latest main branch in the root directory of pennylane-lightning/
# - Have 'gh' CLI installed and authenticated with GitHub
# - Have 'jq' installed for JSON processing
#
# Usage Instructions:
# The script supports different phases of the release process. The script should run on the root
# directory of the pennylane-lightning repository and in main branch.
# Run them in sequence:
#
# 1. Create Release Candidate (creates branches and PRs):
#    bash scripts/create_lightning_rc.sh -s 0.45.0 -r 0.46.0 -n 0.47.0 -p 2.0.0 --create_rc
#
# 2. Test Lightning Installation (validates RC build):
#    bash scripts/create_lightning_rc.sh -s 0.45.0 -r 0.46.0 -n 0.47.0 -p 2.0.0 --lightning_test
#
# 3. Create Release (creates GitHub release):
#    bash scripts/create_lightning_rc.sh -s 0.45.0 -r 0.46.0 -n 0.47.0 -p 2.0.0 --release
#
# 4. Handle Release Assets (upload wheels and source distributions):
#    bash scripts/create_lightning_rc.sh -s 0.45.0 -r 0.46.0 -n 0.47.0 -p 2.0.0 --release_assets
#
# Version flags:
# -s/--stable_version: Current stable release (e.g., 0.45.0)
# -r/--release_version: Version being released (e.g., 0.46.0, or a pre-release such as 0.46.0b3)
# -n/--next_version: Next development version (e.g., 0.47.0). Not used for pre-releases, since main keeps its version
# -p/--pennylane_version: Matching PennyLane release version (e.g., 2.0.0) for Docker compat workflows
#
# Branches are named after the X.Y.Z part of the release version (e.g., v0.46.0_rc for 0.46.0b3),
# while the tag and the package version use the full release version (e.g., v0.46.0b3).
#
# Use the --help option to see all available options.

# Set version numbers
STABLE_VERSION=0.45.0      # Current stable version | https://github.com/PennyLaneAI/pennylane-lightning/releases
RELEASE_VERSION=0.46.0     # Upcoming release version | https://test.pypi.org/project/pennylane-lightning/#history
NEXT_VERSION=0.47.0        # Next version to be developed | RELEASE_VERSION + 1
PENNYLANE_VERSION=2.0.0    # Matching PennyLane release version | https://github.com/PennyLaneAI/pennylane/releases

IS_TEST=true

# Debug option
# To avoid pushing any branch or PR to GitHub. Set to true
LOCAL_TEST=true

# Exit if not running on Linux
if [[ "$OSTYPE" != "linux-gnu"* ]]; then
    echo "This script must be run from a Linux environment."
    exit 1
fi

# Check if gh CLI, and jq are installed, authenticated, and the correct version
if ! command -v gh &> /dev/null; then
    echo "gh CLI could not be found"
    exit 1
fi

if ! gh auth status >/dev/null 2>&1; then
    echo "You need to login: gh auth login"
    exit 1
fi

GH_VERSION=$(gh --version | sed 's/gh version \([[:digit:]]\+\.[[:digit:]]\+\.[[:digit:]]\+\).*/\1/')
if [ "$(printf '%s\n' "2.83.0" "$GH_VERSION" | sort -V | head -n1)" != "2.83.0" ]; then
    echo "gh CLI version must be >= 2.83.0. Current version: $GH_VERSION"
    exit 1
fi

if ! command -v jq &> /dev/null; then
    echo "jq could not be found"
    exit 1
fi

# --------------------------------------------------------------------------------------------------
# Script functions
# --------------------------------------------------------------------------------------------------
help(){

    echo "Usage: create_lightning_rc.sh [OPTIONS]"
    echo ""
    echo "Options:"
    echo "  -s, --stable_version [version]    Specify the stable version. Default $STABLE_VERSION"
    echo "  -r, --release_version [version]   Specify the release version (X.Y.Z or a pre-release like X.Y.ZbN). Default $RELEASE_VERSION"
    echo "  -n, --next_version [version]      Specify the new version. Default $NEXT_VERSION"
    echo "  -p, --pennylane_version [version] Specify the matching PennyLane version (e.g. 2.0.0). Default $PENNYLANE_VERSION"
    echo "  -t, --test [bool]                 Run on test version, gh pr create with --dry-run. Default $IS_TEST"
    echo "  --create_rc                       Create a release candidate"
    echo "  --lightning_test                  Run Lightning tests"
    echo "  --release                         Perform release actions on GitHub"
    echo "  --release_assets                  Handle release assets to upload"
    echo "  --run_id [id]                     Optional upload_wheel_to_pypi.yml run ID for --release_assets"
    echo "  -h, --help                        Show this help message"
}

ROOT_DIR="$(pwd)"

if [ ! -d "${ROOT_DIR}/.git" ]; then
    echo "You should to run the script on the root directory of the repository"
    exit 1
fi

CHANGELOG_FILE="$ROOT_DIR/.github/CHANGELOG.md"
PL_VERSION_FILE="$ROOT_DIR/pennylane_lightning/core/_version.py"

# PennyLane2 builds are only published on TestPyPI
PENNYLANE2_PIP_ARGS="--extra-index-url https://test.pypi.org/simple/"

# Utils functions
use_dry_run(){
    # Check if the script is running for testing. If so, use the --dry-run flag.
    dry_run="--draft"

    if [ "$LOCAL_TEST" == "true" ]; then
        dry_run="--dry-run"
    fi

    echo $dry_run
}

branch_name() {
    local version=$1
    local suffix=$2
    local branch

    # The expression ${suffix:+_${suffix}} adds "_$suffix" ONLY if suffix is not empty.
    branch="v${version}${suffix:+_${suffix}}"

    if [ "$IS_TEST" == "true" ]; then
        # The same logic applies here for the test branch.
        branch="test_v${version}${suffix:+_${suffix}}_alpha"
    fi

    # Convert to lowercase at the end.
    echo "$branch" | tr '[:upper:]' '[:lower:]'
}

test_pennylane_version(){
    # Test if the Pennylane Lightning version is correct

    backends=(
        "lightning.qubit"
        "lightning.gpu"
        "lightning.kokkos"
        "lightning.amdgpu"
    )

    while IFS= read -r line; do
        backend=$(echo "$line" | awk '{print $2}')
        if [[ " ${backends[*]} " == *" $backend "* ]]; then
            # The RC branch is versioned X.Y.Z-rcN, which pip reports as X.Y.ZrcN
            if [[ "$line" == *"-${BRANCH_VERSION}rc"* ]]; then
                echo "✅  Correct version for backend: $backend"
            else
                echo "❌  Wrong version for backend: $backend"
            fi
            # Remove backend from list
            backends=("${backends[@]/$backend}")
            backends=($(printf "%s\n" "${backends[@]}" | grep -v '^$'))
        else
            echo "Unknown backend: $backend"
            continue
        fi
    done <<< $(python -c "import pennylane2 as qp; qp.about(); exit()"  | grep -- '- lightning')

    # If list is not empty, print remaining backends
    if [[ ${#backends[@]} -gt 0 ]]; then
        echo "⚠️  Missing backends: " "${backends[@]}"
    fi
}

create_release_notes(){
    # Create the release notes for the release (omit the top # Release heading and trailing ---)
    changelog_lower_bound=$(grep -m 1 -n -- "^---$" "${CHANGELOG_FILE}" | cut -d: -f1)
    if [ -z "${changelog_lower_bound}" ] || [ "${changelog_lower_bound}" -le 2 ]; then
        echo "❌  Could not find valid '---' section separator in ${CHANGELOG_FILE}."
        exit 1
    fi
    sed -n "2,$((changelog_lower_bound - 1))p" "${CHANGELOG_FILE}" \
        | sed '1{/^$/d;}' \
        | sed ':a;N;$!ba;s/\n *\[(#/ \[(#/g' \
        | sed 's|^- |* |' > "${ROOT_DIR}/release_notes.md"
}

add_CHANGELOG_entry(){
    # Add a new entry to the CHANGELOG
    local changelog_entry=$1
    local PR_number=$2

    # Only the first match, which is the section of the release in progress
sed -i "0,/<h3>Internal changes ⚙️<\/h3>/{/<h3>Internal changes ⚙️<\/h3>/a \\
\\
- $changelog_entry\\
  [(#${PR_number})](https://github.com/PennyLaneAI/pennylane-lightning/pull/${PR_number})
}" $CHANGELOG_FILE
}

# Release functions

create_release_candidate_branch() {
    # Create a new branch for the release candidate

    # Clean up and checkout main
    git reset --hard
    git checkout main
    git pull origin main

    # Create branches
    for branch in base rc; do
        git checkout -b $(branch_name ${BRANCH_VERSION} ${branch})
        if [ "$LOCAL_TEST" == "false" ]; then
        git push --set-upstream origin $(branch_name ${BRANCH_VERSION} ${branch})
        fi
    done
    git checkout $(branch_name ${BRANCH_VERSION} rc)
    if [ "$LOCAL_TEST" == "false" ]; then
        git pull
    fi

    # Update lightning version
    sed -i "/__version__/d" $PL_VERSION_FILE
    if [ "$IS_TEST" == "true" ]; then
        dev_number=$(git show main:${PL_VERSION_FILE#${ROOT_DIR}/} | grep "version" | grep -oP 'dev\K[0-9]+')
        echo '__version__ = "'${BRANCH_VERSION}'-rc0-dev'${dev_number}'"' >> $PL_VERSION_FILE
    else
        echo '__version__ = "'${BRANCH_VERSION}'-rc0"' >> $PL_VERSION_FILE
    fi
    sed -i "s|Release ${BRANCH_VERSION}-dev (development release)|Release ${RELEASE_VERSION}|g" $CHANGELOG_FILE

    git add $PL_VERSION_FILE $CHANGELOG_FILE
    git commit -m "Create v${RELEASE_VERSION} RC branch."

    # Update Catalyst dependency
    last_catalyst_commit=$(git ls-remote git@github.com:PennyLaneAI/catalyst.git HEAD | cut -f 1)
    sed -i 's|CATALYST_GIT_TAG "main"|CATALYST_GIT_TAG "'${last_catalyst_commit}'"|g' ${ROOT_DIR}/cmake/support_catalyst.cmake
    git add ${ROOT_DIR}/cmake/support_catalyst.cmake
    git commit -m "Set Catalyst dependency in cmake to commit ${last_catalyst_commit}."

    if [ "$LOCAL_TEST" == "false" ]; then
    git push --set-upstream origin $(branch_name ${BRANCH_VERSION} rc)
    fi
}

create_release_candidate_PR(){
    # Create a PR for the release candidate branch

    git checkout $(branch_name ${BRANCH_VERSION} rc)
    if [ "$LOCAL_TEST" == "false" ]; then
    git pull
    gh pr create $(use_dry_run) \
        --title "Create v${RELEASE_VERSION} RC branch" \
        --body "v${RELEASE_VERSION} RC branch. This PR was created by an automated script." \
        --head $(branch_name ${BRANCH_VERSION} rc) \
        --base $(branch_name ${BRANCH_VERSION} base) \
        --label 'do not merge','ci:build_wheels','ci:use-multi-gpu-runner','ci:use-gpu-runner','urgent'
    fi
}

create_docker_PR(){
    # Create a PR for the Docker test in PTM

    git checkout main
    git pull origin main
    git checkout -b $(branch_name ${BRANCH_VERSION} docker)

    sed -i "s|lightning-version: .*|lightning-version: v${BRANCH_VERSION}_rc|g" "${ROOT_DIR}/.github/workflows/compat-docker-release.yml"
    sed -i "s|pennylane-version: .*|pennylane-version: ${PENNYLANE_RC_BRANCH}|g" "${ROOT_DIR}/.github/workflows/compat-docker-release.yml"

    git add "${ROOT_DIR}/.github/workflows/compat-docker-release.yml"
    # Already up to date when an earlier pre-release of the same version updated it
    if ! git diff --cached --quiet; then
        git commit -m "Update compat-docker-release.yml to use v${BRANCH_VERSION}_rc and ${PENNYLANE_RC_BRANCH}"
    fi

    add_CHANGELOG_entry "Test Docker images for v${RELEASE_VERSION} RC branch." "0000"
    git add $CHANGELOG_FILE
    git commit -m "Add CHANGELOG entry for Docker test"

    if [ "$LOCAL_TEST" == "false" ]; then
    git push --set-upstream origin $(branch_name ${BRANCH_VERSION} docker)

    gh pr create $(use_dry_run) \
        --title "Docker test for v${RELEASE_VERSION} RC branch" \
        --body "Docker test for v${RELEASE_VERSION} RC branch (PennyLane \`${PENNYLANE_RC_BRANCH}\`). This PR was created by an automated script." \
        --head $(branch_name ${BRANCH_VERSION} docker) \
        --base main \
        --label 'urgent'
    fi
}

new_changelog_entry(){

PR_number=$1
PR_author=$2

new_changelog_text=$(
cat <<EOF
# Release ${NEXT_VERSION}-dev (development release)

<h3>New features since last release</h3>

<h3>Improvements 🛠</h3>

<h3>Breaking changes 💔</h3>

<h3>Deprecations 👋</h3>

<h3>Documentation 📝</h3>

<h3>Bug fixes 🐛</h3>

<h3>Internal changes ⚙️</h3>

- Bumped the version.
    [(#${PR_number})](https://github.com/PennyLaneAI/pennylane-lightning/pull/${PR_number})

<h3>Contributors ✍️</h3>

This release contains contributions from (in alphabetical order):

${PR_author}

---

EOF
)
echo "$new_changelog_text"
}

create_version_bump_PR(){
    # Create a PR for the new version

    git checkout main
    git pull origin main
    git checkout -b $(branch_name ${BRANCH_VERSION} bump)

    # Update lightning version
    sed -i "/__version__/d" $PL_VERSION_FILE
    if [ "$IS_TEST" == "true" ]; then
        echo '__version__ = "'${NEXT_VERSION}'-alpha1-dev0"' >> $PL_VERSION_FILE
    else
        echo '__version__ = "'${NEXT_VERSION}'-dev0"' >> $PL_VERSION_FILE
    fi

    git add $PL_VERSION_FILE
    git commit -m "Bump version to v${NEXT_VERSION}."

    if [ "$LOCAL_TEST" == "false" ]; then
    git push --set-upstream origin $(branch_name ${BRANCH_VERSION} bump)

    gh pr create $(use_dry_run) \
        --title "Bump version to v${NEXT_VERSION}-dev" \
        --body "Bump version to v${NEXT_VERSION}-dev. This PR was created by an automated script." \
        --head $(branch_name ${BRANCH_VERSION} bump) \
        --base main \
        --label 'ci:build_wheels','ci:use-multi-gpu-runner','ci:use-gpu-runner','urgent'
    fi

    if [ "$LOCAL_TEST" == "true" ]; then
        PR_number="0000"
        PR_author="PennyLaneAI"
    else
        PR_author=$(gh pr view --json author --jq '.author.login')
        PR_number=$(gh pr view --json number --jq .number)
    fi

    new_changelog_text=$(new_changelog_entry "${PR_number}" "${PR_author}")

    # Update CHANGELOG with new_changelog_entry
    {
        echo "$new_changelog_text"
        echo ""
        cat $CHANGELOG_FILE
    } > ${ROOT_DIR}/temp_changelog.md && mv ${ROOT_DIR}/temp_changelog.md $CHANGELOG_FILE

    sed -i "s|Release ${BRANCH_VERSION}-dev (development release)|Release ${RELEASE_VERSION}|g" $CHANGELOG_FILE

    git add $CHANGELOG_FILE
    git commit -m "Update CHANGELOG.md with new version entry."

    # Update RNG salt
    for i in ${ROOT_DIR}/tests/pytest.ini ${ROOT_DIR}/mpitests/pytest.ini ; do
        sed -i "/rng_salt = /d" $i
        echo "rng_salt = v${RELEASE_VERSION}" >> $i
        git add $i
    done
    git commit -m "Set rng_salt to v${RELEASE_VERSION} in tests/pytest.ini and mpitests/pytest.ini."

    if [ "$LOCAL_TEST" == "false" ]; then
    git push origin $(branch_name ${BRANCH_VERSION} bump)
    fi
}

test_install_lightning(){
    # Test Lightning installation

    git checkout $(branch_name ${BRANCH_VERSION} rc)
    if [ "$LOCAL_TEST" == "false" ]; then
        git pull
    fi

    # Test installation of lightning default backends
    pip install --group dev
    for backend in qubit gpu kokkos amdgpu; do
        PL_BACKEND=lightning_${backend} python ${ROOT_DIR}/scripts/configure_pyproject_toml.py
        PL_BACKEND=lightning_${backend} python -m pip install ${PENNYLANE2_PIP_ARGS} . -v
    done

    # Test import
    is_installed_backend=$(test_pennylane_version)

    # Test installation of lightning custom compiles options

    # Lightning Kokkos and MPI
    pip uninstall -y pennylane_lightning_kokkos
    PL_BACKEND="lightning_kokkos" python ${ROOT_DIR}/scripts/configure_pyproject_toml.py
    CMAKE_ARGS="-DENABLE_MPI=ON -DKokkos_ENABLE_CUDA=OFF -DKokkos_ENABLE_OPENMP=ON" python -m pip install ${PENNYLANE2_PIP_ARGS} . -v

    # Test import
    is_installed_kokkos_mpi=$(test_pennylane_version | grep lightning.kokkos)

    # Lightning GPU with MPI
    pip uninstall -y pennylane_lightning_gpu
    PL_BACKEND="lightning_gpu" python ${ROOT_DIR}/scripts/configure_pyproject_toml.py
    CMAKE_ARGS="-DENABLE_MPI=ON" python -m pip install ${PENNYLANE2_PIP_ARGS} . -v

    # Test import
    is_installed_gpu_mpi=$(test_pennylane_version| grep lightning.gpu)

    echo "Installed backends:"
    echo "- Lightning Default:"
    echo "$is_installed_backend"
    echo "- Lightning Kokkos (MPI):"
    echo "$is_installed_kokkos_mpi"
    echo "- Lightning GPU (MPI):"
    echo "$is_installed_gpu_mpi"
}

download_artifacts_gh(){
    # Download the artifacts from the GitHub Actions runs

    wheels_runners=$(gh run list --branch $(branch_name ${BRANCH_VERSION} rc) \
        --json status,workflowName,databaseId | jq '.[] | select(.workflowName | contains("Wheel"))')

    completed_runners=$(echo "$wheels_runners" | jq -r '. | select(.status == "completed") | .databaseId')

    incomplete_runners=$(echo "$wheels_runners" | jq -r '. | select(.status != "completed") ')

    mkdir -p ${ROOT_DIR}/Wheels

    for runner in $completed_runners; do
        echo "Downloading artifacts for runner: $runner"
        gh run download --dir ${ROOT_DIR}/Wheels $runner
    done

    echo "Incomplete runner found:"
    echo "$incomplete_runners" | jq .
}

test_wheels_for_unwanted_libraries(){
    # Test for unwanted libraries in the wheels

    pushd Wheels

    for wheel in *.zip/*.whl; do
        cp "$wheel" .
    done

    python ${ROOT_DIR}/scripts/validate_attrs.py

    popd
}

create_release_branch(){
    # Create the release branch

    git checkout $(branch_name ${BRANCH_VERSION} rc)

    if [ "$LOCAL_TEST" == "false" ]; then
    git pull
    gh pr comment $(branch_name ${BRANCH_VERSION} rc) \
        --body "Forked as v${BRANCH_VERSION}_release to be released with tag v${RELEASE_VERSION}"
    fi

    # Create the release branch
    git checkout -b $(branch_name ${BRANCH_VERSION} release)

    # Update version
    sed -i "/__version__/d" $PL_VERSION_FILE
    if [ "$IS_TEST" == "true" ]; then
        echo '__version__ = "'${BRANCH_VERSION}'-alpha"' >> $PL_VERSION_FILE
    else
        echo '__version__ = "'${RELEASE_VERSION}'"' >> $PL_VERSION_FILE
    fi

    git add $PL_VERSION_FILE
    git commit -m "Pre-release updates"
    if [ "$LOCAL_TEST" == "false" ]; then
    git push --set-upstream origin $(branch_name ${BRANCH_VERSION} release)
    fi
}

create_GitHub_release(){
    # Create the GitHub release as draft
    git checkout $(branch_name ${BRANCH_VERSION} release)
    if [ "$LOCAL_TEST" == "false" ]; then
        git pull
    fi

    create_release_notes

    # Pre-releases are marked as such so they never replace the stable release as "Latest"
    release_type_flag="--latest"
    if [ "${BRANCH_VERSION}" != "${RELEASE_VERSION}" ]; then
        release_type_flag="--prerelease"
    fi

    # Create tag
    git tag -a "$(branch_name ${RELEASE_VERSION})" -m "Release ${RELEASE_VERSION}"
    if [ "$LOCAL_TEST" == "false" ]; then
    git push origin "$(branch_name ${RELEASE_VERSION})"

    gh release create $(branch_name ${RELEASE_VERSION}) \
        --target $(branch_name ${BRANCH_VERSION} release) \
        --title "Release ${RELEASE_VERSION}" \
        --notes-file ${ROOT_DIR}/release_notes.md \
        --draft ${release_type_flag}
    fi
    rm ${ROOT_DIR}/release_notes.md

    # upload_wheel_to_pypi.yml only runs on the "released" event, which GitHub does not send for pre-releases
    if [ "${BRANCH_VERSION}" != "${RELEASE_VERSION}" ]; then
        echo "⚠️  Publishing a pre-release does not upload the wheels to PyPI."
        echo "Once Catalyst and PennyLane are ready, upload to PyPI while still a draft, wait for it to finish, attach the 35 artifacts, and then publish:"
        echo "    gh workflow run upload_wheel_to_pypi.yml --ref $(branch_name ${RELEASE_VERSION})"
        echo "    bash scripts/create_lightning_rc.sh -s ${STABLE_VERSION} -r ${RELEASE_VERSION} -n ${NEXT_VERSION} -p ${PENNYLANE_VERSION} -t ${IS_TEST} --release_assets"
        echo "    gh release edit $(branch_name ${RELEASE_VERSION}) --draft=false"
    else
        echo "⚠️  Publishing the release uploads the wheels to PyPI. Once Catalyst and PennyLane are ready, publish it, wait for upload_wheel_to_pypi.yml to finish, and attach the release assets:"
        echo "    gh release edit $(branch_name ${RELEASE_VERSION}) --draft=false"
        echo "    bash scripts/create_lightning_rc.sh -s ${STABLE_VERSION} -r ${RELEASE_VERSION} -n ${NEXT_VERSION} -p ${PENNYLANE_VERSION} -t ${IS_TEST} --release_assets"
    fi
}

download_release_artifacts_gh(){
    # Download the 31 wheels and 4 sdists from the upload_wheel_to_pypi.yml run for this tag
    local tag
    tag="$(branch_name ${RELEASE_VERSION})"

    local run_id="${ARTIFACT_RUN_ID}"
    if [ -n "${run_id}" ]; then
        if ! [[ "${run_id}" =~ ^[0-9]+$ ]]; then
            echo "❌  Invalid --run_id '${run_id}' (must be numeric)."
            exit 1
        fi
        local run_meta run_path run_branch run_status bad_jobs_counts bad_jobs
        run_meta=$(gh api "repos/{owner}/{repo}/actions/runs/${run_id}" \
            --jq '(.path // ""), (.head_branch // ""), (.status // "")')
        { read -r run_path; read -r run_branch; read -r run_status; } <<< "${run_meta}"
        if [[ "${run_path}" != ".github/workflows/upload_wheel_to_pypi.yml" ]]; then
            echo "❌  Run ${run_id} is from '${run_path}', expected '.github/workflows/upload_wheel_to_pypi.yml'."
            exit 1
        fi
        if [[ "${run_branch}" != "${tag}" ]]; then
            echo "❌  Run ${run_id} was built for '${run_branch}', expected tag '${tag}'."
            exit 1
        fi
        if [[ "${run_status}" != "completed" ]]; then
            echo "❌  Run ${run_id} has status '${run_status}', expected 'completed'."
            exit 1
        fi
        bad_jobs_counts=$(gh api --paginate "repos/{owner}/{repo}/actions/runs/${run_id}/jobs?per_page=100" \
            --jq '[.jobs[] | select(.name != "Upload wheels to PyPI" and .conclusion != "success" and .conclusion != "skipped")] | length')
        bad_jobs=$(echo "${bad_jobs_counts}" | awk '{s+=$1} END {print s+0}')
        if [ "${bad_jobs}" -gt 0 ]; then
            echo "❌  Run ${run_id} had ${bad_jobs} unsuccessful build job(s)."
            exit 1
        fi
    else
        # Pick the most recent completed run for this tag whose build jobs succeeded
        # and that has unexpired artifacts (a retry run via artifact_run_id has 0 artifacts of its own)
        local candidates candidate conclusion bad_jobs_counts bad_jobs artifact_counts count
        candidates=$(gh run list --workflow upload_wheel_to_pypi.yml --branch "${tag}" \
            --status completed --limit 10 --json databaseId,conclusion \
            --jq '.[] | select(.conclusion == "success" or .conclusion == "failure") | "\(.databaseId) \(.conclusion)"')
        while read -r candidate conclusion; do
            [ -z "${candidate}" ] && continue
            if [ "${conclusion}" != "success" ]; then
                bad_jobs_counts=$(gh api --paginate "repos/{owner}/{repo}/actions/runs/${candidate}/jobs?per_page=100" \
                    --jq '[.jobs[] | select(.name != "Upload wheels to PyPI" and .conclusion != "success" and .conclusion != "skipped")] | length')
                bad_jobs=$(echo "${bad_jobs_counts}" | awk '{s+=$1} END {print s+0}')
                [ "${bad_jobs}" -gt 0 ] && continue
            fi
            artifact_counts=$(gh api --paginate "repos/{owner}/{repo}/actions/runs/${candidate}/artifacts?per_page=100" \
                --jq '[.artifacts[] | select(.expired == false)] | length')
            count=$(echo "${artifact_counts}" | awk '{s+=$1} END {print s+0}')
            if [ "${count}" -gt 0 ]; then
                run_id="${candidate}"
                break
            fi
        done <<< "${candidates}"
    fi

    if [ -z "${run_id}" ]; then
        echo "❌  No completed upload_wheel_to_pypi.yml run with unexpired artifacts found for tag ${tag}."
        echo "    Wait for upload_wheel_to_pypi.yml to complete on ${tag}, pass --run_id <id>, or download from PyPI."
        exit 1
    fi

    rm -rf "${ROOT_DIR}/Release_Assets"
    mkdir -p "${ROOT_DIR}/Release_Assets"

    echo "Downloading release assets from upload_wheel_to_pypi.yml run ${run_id} (${tag})..."
    gh run download "${run_id}" --dir "${ROOT_DIR}/Release_Assets"
}

upload_release_assets_gh(){
    # Upload the downloaded wheels and sdists so the GitHub release assets match PyPI byte-for-byte
    local tag
    tag="$(branch_name ${RELEASE_VERSION})"

    local wheels sdists
    mapfile -t wheels < <(find "${ROOT_DIR}/Release_Assets" -name '*.whl' | sort)
    mapfile -t sdists < <(find "${ROOT_DIR}/Release_Assets" -name '*.tar.gz' | sort)

    echo "Found ${#wheels[@]} wheels and ${#sdists[@]} sdists."

    if [ "${#wheels[@]}" -eq 0 ] || [ "${#sdists[@]}" -eq 0 ]; then
        echo "❌  Missing wheels or sdists in ${ROOT_DIR}/Release_Assets."
        exit 1
    fi

    if [ "${#wheels[@]}" -ne 31 ] || [ "${#sdists[@]}" -ne 4 ]; then
        echo "⚠️  Expected 31 wheels and 4 sdists, found ${#wheels[@]} wheels and ${#sdists[@]} sdists."
    fi

    if [ "$LOCAL_TEST" == "false" ]; then
        gh release upload "${tag}" "${wheels[@]}" "${sdists[@]}" --clobber
    else
        echo "LOCAL_TEST=true: skipping gh release upload for ${tag}."
    fi
}

create_merge_PR(){
    # Create the merge branch to merge the RC into main and bump the version with NEXT_VERSION-dev

    git checkout $(branch_name ${BRANCH_VERSION} "release")
    if [ "$LOCAL_TEST" == "false" ]; then
        git pull
    fi
    git checkout -b $(branch_name ${BRANCH_VERSION} "rc_merge")

    if [ "${BRANCH_VERSION}" == "${RELEASE_VERSION}" ]; then
        merge_target="v${NEXT_VERSION}-dev"
        sed -i "/__version__/d" $PL_VERSION_FILE
        if [ "$IS_TEST" == "true" ]; then
            echo '__version__ = "'${NEXT_VERSION}'-alpha1-dev0"' >> $PL_VERSION_FILE
        else
            echo '__version__ = "'${NEXT_VERSION}'-dev0"' >> $PL_VERSION_FILE
        fi
        git add $PL_VERSION_FILE
        git commit -m "Bump version to ${NEXT_VERSION}-dev0"
    else
        # main kept its version and its development CHANGELOG section during the pre-release
        merge_target="main"
        git fetch origin main
        git checkout origin/main -- $PL_VERSION_FILE
        sed -i "s|^# Release ${RELEASE_VERSION}$|# Release ${BRANCH_VERSION}-dev (development release)|" $CHANGELOG_FILE
        git add $PL_VERSION_FILE $CHANGELOG_FILE
        git commit -m "Restore the main version and development CHANGELOG section"
    fi

    sed -i 's/set(CATALYST_GIT_TAG *"[^"]*" *CACHE STRING "GIT_TAG value to build Catalyst")/set(CATALYST_GIT_TAG "main" CACHE STRING "GIT_TAG value to build Catalyst")/' ${ROOT_DIR}/cmake/support_catalyst.cmake
    git add ${ROOT_DIR}/cmake/support_catalyst.cmake
    git commit -m "Restore Catalyst GIT_TAG to main"

    sed -i "s|lightning-version: .*|lightning-version: v${BRANCH_VERSION}_rc|g" "${ROOT_DIR}/.github/workflows/compat-docker-release.yml"
    sed -i "s|pennylane-version: .*|pennylane-version: ${PENNYLANE_RC_BRANCH}|g" "${ROOT_DIR}/.github/workflows/compat-docker-release.yml"
    git add "${ROOT_DIR}/.github/workflows/compat-docker-release.yml"
    # The stable CI still targets the previous stable release during pre-releases
    if [ "${BRANCH_VERSION}" == "${RELEASE_VERSION}" ]; then
        sed -i "s|lightning-version: .*|lightning-version: v${RELEASE_VERSION}|g" "${ROOT_DIR}/.github/workflows/compat-docker-stable.yml"
        sed -i "s|pennylane-version: .*|pennylane-version: v${PENNYLANE_VERSION}|g" "${ROOT_DIR}/.github/workflows/compat-docker-stable.yml"
        git add "${ROOT_DIR}/.github/workflows/compat-docker-stable.yml"
    fi
    if ! git diff --cached --quiet; then
        git commit -m "Update Docker workflows for new release version"
    fi

    # Create a PR to merge the RC into main
    if [ "$LOCAL_TEST" == "true" ]; then
        PR_number="0000"
    else

        git push --set-upstream origin $(branch_name ${BRANCH_VERSION} "rc_merge")

        gh pr create $(use_dry_run) \
        --title "Merge RC v${BRANCH_VERSION}_rc to ${merge_target}" \
        --body "v${RELEASE_VERSION} RC merge branch. This PR was created by an automated script." \
        --head $(branch_name ${BRANCH_VERSION} "rc_merge") \
        --base main \
        --label 'ci:build_wheels','ci:use-multi-gpu-runner','ci:use-gpu-runner','urgent'

        PR_number=$(gh pr view --json number --jq .number)
    fi

    add_CHANGELOG_entry "Merge RC v${RELEASE_VERSION} rc to main" "${PR_number}"
    git add $CHANGELOG_FILE
    git commit -m "Add CHANGELOG entry for RC merge"

    if [ "$LOCAL_TEST" == "false" ]; then
        git push origin $(branch_name ${BRANCH_VERSION} "rc_merge")
    fi
}

# --------------------------------------------------------------------------------------------------
# Script body
# --------------------------------------------------------------------------------------------------

POSITIONAL_ARGS=()

CREATE_RC="false"
LIGHTNING_TEST="false"
RELEASE_ACTION="false"
RELEASE_ASSETS="false"
ARTIFACT_RUN_ID=""

while [[ $# -gt 0 ]]; do
  case $1 in
    -h|--help)
      help
      exit 0
      ;;
    -s|--stable_version)
      STABLE_VERSION="$2"
      shift # past argument
      shift # past value
      ;;
    -r|--release_version)
      RELEASE_VERSION="$2"
      shift # past argument
      shift # past value
      ;;
    -n|--next_version)
      NEXT_VERSION="$2"
      shift # past argument
      shift # past value
      ;;
    -p|--pennylane_version)
      PENNYLANE_VERSION="$2"
      shift # past argument
      shift # past value
      ;;
    -t|--test)
      IS_TEST="$2"
      shift # past argument
      shift # past value
      ;;
    --create_rc)
      CREATE_RC="true"
      shift # past argument
      ;;
    --lightning_test)
      LIGHTNING_TEST="true"
      shift # past argument
      ;;
    --release)
      RELEASE_ACTION="true"
      shift # past argument
      ;;
    --release_assets)
      RELEASE_ASSETS="true"
      shift # past argument
      ;;
    --run_id)
      if [ $# -lt 2 ]; then
        echo "Option $1 requires a value."
        exit 1
      fi
      ARTIFACT_RUN_ID="$2"
      shift # past argument
      shift # past value
      ;;
    -*|--*)
      echo "Unknown option $1"
      echo "Use the option --help' for more information."
      exit 1
      ;;
    *)
      POSITIONAL_ARGS+=("$1") # save positional arg
      shift # past argument
      ;;
  esac
done

set -- "${POSITIONAL_ARGS[@]}" # restore positional parameters

# If not a test run
if [ "$IS_TEST" == "false" ]; then
    LOCAL_TEST=false
fi

if ! [[ "${RELEASE_VERSION}" =~ ^[0-9]+\.[0-9]+\.[0-9]+((a|b|rc)[0-9]+)?$ ]]; then
    echo "Invalid release version '${RELEASE_VERSION}'. Use X.Y.Z or a pre-release such as X.Y.ZbN."
    exit 1
fi

if ! [[ "${PENNYLANE_VERSION}" =~ ^[0-9]+\.[0-9]+\.[0-9]+((a|b|rc)[0-9]+)?$ ]]; then
    echo "Invalid PennyLane version '${PENNYLANE_VERSION}'. Use X.Y.Z or a pre-release such as X.Y.ZbN."
    exit 1
fi

if [ -n "${ARTIFACT_RUN_ID}" ] && ! [[ "${ARTIFACT_RUN_ID}" =~ ^[0-9]+$ ]]; then
    echo "Invalid run ID '${ARTIFACT_RUN_ID}' (must be numeric)."
    exit 1
fi

# The CI workflows look for vX.Y.Z_rc branches, so pre-releases keep the X.Y.Z branch names
BRANCH_VERSION=$(echo "${RELEASE_VERSION}" | sed -E 's/(a|b|rc)[0-9]+$//')
PENNYLANE_BRANCH_VERSION=$(echo "${PENNYLANE_VERSION}" | sed -E 's/(a|b|rc)[0-9]+$//')
PENNYLANE_RC_BRANCH="v${PENNYLANE_BRANCH_VERSION}-rc0"

echo "STABLE_VERSION: $STABLE_VERSION"
echo "RELEASE_VERSION: $RELEASE_VERSION"
echo "BRANCH_VERSION: $BRANCH_VERSION"
echo "NEXT_VERSION: $NEXT_VERSION"
echo "PENNYLANE_VERSION: $PENNYLANE_VERSION (RC branch: $PENNYLANE_RC_BRANCH)"
echo "IS_TEST: $IS_TEST"
echo "CREATE_RC: $CREATE_RC"
echo "LIGHTNING_TEST: $LIGHTNING_TEST"
echo "RELEASE_ACTION: $RELEASE_ACTION"
echo "RELEASE_ASSETS: $RELEASE_ASSETS"

# Abort before any branch is pushed if the release tag is already taken
if [ "$CREATE_RC" == "true" ] || [ "$RELEASE_ACTION" == "true" ]; then
    if git ls-remote --exit-code --tags origin "refs/tags/$(branch_name ${RELEASE_VERSION})" > /dev/null; then
        echo "Tag $(branch_name ${RELEASE_VERSION}) already exists on origin. Choose another release version."
        exit 1
    fi
fi

if [ "$CREATE_RC" == "true" ]; then
    create_release_candidate_branch
    create_release_candidate_PR
    create_docker_PR
    # Like PennyLane and Catalyst, main keeps its X.Y.Z-devN version during a pre-release
    if [ "${BRANCH_VERSION}" == "${RELEASE_VERSION}" ]; then
        create_version_bump_PR
    fi
    if [ "$LOCAL_TEST" == "false" ]; then
        # Ensure the nightly RC chain (Lightning -> Catalyst -> PennyLane) is enabled on day 1 of feature freeze
        gh workflow enable upload-nightly-rc-release.yml
    fi
    git checkout main
    git pull origin main
fi

if [ "$LIGHTNING_TEST" == "true" ]; then
    test_install_lightning
    download_artifacts_gh
    test_wheels_for_unwanted_libraries
fi

if [ "$RELEASE_ACTION" == "true" ]; then
    create_release_branch
    create_GitHub_release
    create_merge_PR
fi

if [ "$RELEASE_ASSETS" == "true" ]; then
    download_release_artifacts_gh
    upload_release_assets_gh
fi
