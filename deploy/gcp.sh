#!/usr/bin/env bash
# Deploy the GB Power Price Sandbox to Google Cloud Run, set up to cost as little as possible:
# the app scales to zero when idle (slower first load, nothing billed in between).
#
#   Cloud Scheduler (10:15 London) -> Cloud Run Job (live: retrain, forecast, plan, score) --> Postgres
#   Cloud Scheduler (10:45 London) -> Cloud Run Job (pretrain) --writes--> GCS bucket
#   Users -> Cloud Run Service (Streamlit) <--reads-- bucket (mounted at /app/data) and Postgres
#
# Usage:  PROJECT=my-project deploy/gcp.sh <step> [<step> ...]
# Steps, in first-time order:
#   setup     enable APIs; create bucket, service account, image repo; grant permissions
#   secret    store the Postgres URL in Secret Manager (prompts for it; never echoed)
#   seed      upload your local data/ cache to the bucket (skips re-downloading years of data)
#   build     build the image with Cloud Build, tag it with the commit, push it
#   service   deploy (or update) the Streamlit app
#   job       deploy (or update) the daily pretrain job, then run it once
#   live      deploy (or update) the daily live-forecast job (run it by hand after 10:00 London)
#   schedule  create (or update) the daily triggers for both jobs
#   trigger   deploy automatically on every push to main (connects GitHub; run it twice the first time)
#   all       every step above except trigger, in order
# Day-to-day:
#   images    list deployable image tags (one per commit built), newest first
#   rollback  point the app and both jobs at an older image: TAG=<commit> deploy/gcp.sh rollback
# Re-running a step is safe. Once `trigger` is set up, merging to main deploys (via
# deploy/cloudbuild.yaml); `build service job live` still ships the checked-out code by hand.
set -euo pipefail

: "${PROJECT:?set PROJECT to your Google Cloud project id}"
REGION="${REGION:-europe-west2}"
BUCKET="${BUCKET:-${PROJECT}-gbps-data}"
SERVICE="${SERVICE:-gb-price-sandbox}"
JOB="${JOB:-gbps-pretrain}"
LIVE_JOB="${LIVE_JOB:-gbps-live}"
DB_SECRET="${DB_SECRET:-gbps-database-url}"
REPO="${REPO:-apps}"
SA_NAME="${SA_NAME:-gbps-runner}"
LIVE_SCHEDULE="${LIVE_SCHEDULE:-15 10 * * *}"  # Europe/London: just after the 10:00 D-1 issue time
SCHEDULE="${SCHEDULE:-45 10 * * *}"            # pretrain: after the live job, so the two never
                                               # write the bucket's data cache at the same time
PUBLIC="${PUBLIC:-true}"               # false: only authenticated callers (e.g. behind IAP)
MAX_INSTANCES="${MAX_INSTANCES:-1}"    # one instance: caps cost even if Train is hammered

SA="${SA_NAME}@${PROJECT}.iam.gserviceaccount.com"
IMAGE="${REGION}-docker.pkg.dev/${PROJECT}/${REPO}/gb-price-sandbox"
DATA_FLAGS=(
  --add-volume "name=data,type=cloud-storage,bucket=${BUCKET}"
  --add-volume-mount "volume=data,mount-path=/app/data"
  --service-account "${SA}"
)
# The commit being deployed, recorded in the model registry ("-dirty": uncommitted changes, which
# Cloud Build uploads too).
GIT_SHA="$(git rev-parse --short HEAD 2>/dev/null || echo unknown)"
git diff --quiet HEAD 2>/dev/null || GIT_SHA="${GIT_SHA}-dirty"
# Image tag to build and deploy: the commit by default. Set TAG to deploy an older build.
TAG_GIVEN="${TAG:+yes}"
TAG="${TAG:-${GIT_SHA}}"
GITHUB_CONNECTION="${GITHUB_CONNECTION:-github}"
TRIGGER="${TRIGGER:-deploy-main}"

gc() { gcloud --project "${PROJECT}" "$@"; }

# --set-secrets for the database URL, if the secret exists (without it the app still serves
# every page except Live forecast).
db_flags() {
  if gc secrets describe "${DB_SECRET}" >/dev/null 2>&1; then
    echo "--set-secrets=GBPS_DATABASE_URL=${DB_SECRET}:latest"
  fi
}

setup() {
  gc services enable run.googleapis.com artifactregistry.googleapis.com \
    cloudbuild.googleapis.com cloudscheduler.googleapis.com storage.googleapis.com \
    secretmanager.googleapis.com
  gc storage buckets describe "gs://${BUCKET}" >/dev/null 2>&1 \
    || gc storage buckets create "gs://${BUCKET}" --location "${REGION}" --uniform-bucket-level-access
  gc iam service-accounts describe "${SA}" >/dev/null 2>&1 \
    || gc iam service-accounts create "${SA_NAME}" --display-name "GB price sandbox runtime"
  gc storage buckets add-iam-policy-binding "gs://${BUCKET}" \
    --member "serviceAccount:${SA}" --role roles/storage.objectAdmin >/dev/null
  # Lets Cloud Scheduler (acting as this account) start the job.
  gc projects add-iam-policy-binding "${PROJECT}" \
    --member "serviceAccount:${SA}" --role roles/run.invoker --condition None >/dev/null
  gc artifacts repositories describe "${REPO}" --location "${REGION}" >/dev/null 2>&1 \
    || gc artifacts repositories create "${REPO}" --repository-format docker --location "${REGION}"
  # Old images cost storage: keep the 10 newest (the rollback window), delete the rest after a week.
  gc artifacts repositories set-cleanup-policies "${REPO}" --location "${REGION}" \
    --policy deploy/cleanup-policy.json --no-dry-run >/dev/null
  # Lets Cloud Build push images, write logs and deploy (deploy/cloudbuild.yaml, on push).
  local build_sa role
  build_sa="$(build_sa)"
  for role in roles/run.admin roles/artifactregistry.writer roles/logging.logWriter; do
    gc projects add-iam-policy-binding "${PROJECT}" \
      --member "serviceAccount:${build_sa}" --role "${role}" --condition None >/dev/null
  done
  gc iam service-accounts add-iam-policy-binding "${SA}" \
    --member "serviceAccount:${build_sa}" --role roles/iam.serviceAccountUser >/dev/null
}

project_number() { gc projects describe "${PROJECT}" --format 'value(projectNumber)'; }

# The account Cloud Build runs as (the project's default compute account).
build_sa() { echo "$(project_number)-compute@developer.gserviceaccount.com"; }

# Fail early, with a hint, if the image for ${TAG} hasn't been built.
require_image() {
  gc artifacts docker images describe "${IMAGE}:${TAG}" >/dev/null 2>&1 || {
    echo "No image tagged ${TAG}: run the build step first, or set TAG (see the images step)" >&2
    exit 1
  }
}

secret() {
  local url
  read -rsp "Postgres URL (postgresql+psycopg://user:password@host/db?sslmode=require): " url
  echo
  [[ "${url}" == postgresql+psycopg://* ]] || { echo "URL must start postgresql+psycopg://" >&2; exit 1; }
  if gc secrets describe "${DB_SECRET}" >/dev/null 2>&1; then
    printf '%s' "${url}" | gc secrets versions add "${DB_SECRET}" --data-file=-
  else
    printf '%s' "${url}" | gc secrets create "${DB_SECRET}" --replication-policy automatic --data-file=-
  fi
  gc secrets add-iam-policy-binding "${DB_SECRET}" \
    --member "serviceAccount:${SA}" --role roles/secretmanager.secretAccessor >/dev/null
}

seed() {
  gc storage rsync --recursive data "gs://${BUCKET}"
}

build() {
  gc builds submit --tag "${IMAGE}:${TAG}" .
  gc artifacts docker tags add "${IMAGE}:${TAG}" "${IMAGE}:latest" >/dev/null
}

service() {
  require_image
  local auth=--allow-unauthenticated
  [[ "${PUBLIC}" == true ]] || auth=--no-allow-unauthenticated
  # --min-instances 0: scale to zero when idle (cold starts, but no idle cost).
  # --cpu-throttling: CPU billed only while handling a request (the cheaper billing mode).
  # --timeout: Streamlit keeps one long-lived connection per browser tab (training runs in it).
  # --session-affinity: Streamlit keeps session state in memory, so stick users to an instance.
  gc run deploy "${SERVICE}" --image "${IMAGE}:${TAG}" --region "${REGION}" \
    --port 8501 --cpu 2 --memory 4Gi --timeout 3600 --session-affinity \
    --min-instances 0 --max-instances "${MAX_INSTANCES}" --cpu-throttling \
    --execution-environment gen2 \
    "${DATA_FLAGS[@]}" --set-env-vars "GBPS_DATA_DIR=/app/data" $(db_flags) "${auth}"
}

job() {
  require_image
  # Pretrain takes well under a minute; billed per second while it runs.
  gc run jobs deploy "${JOB}" --image "${IMAGE}:${TAG}" --region "${REGION}" \
    --command python --args=-m,gb_price_sandbox.pretrain \
    --cpu 1 --memory 2Gi --task-timeout 30m --max-retries 1 \
    "${DATA_FLAGS[@]}" --set-env-vars "GBPS_DATA_DIR=/app/data"
  gc run jobs execute "${JOB}" --region "${REGION}" --wait
}

live() {
  local flags
  flags="$(db_flags)"
  [[ -n "${flags}" ]] || { echo "No ${DB_SECRET} secret: run the secret step first" >&2; exit 1; }
  require_image
  # Retrains (weekly per model) on everything since 2022, so more memory than pretrain. It
  # migrates the database first, then forecasts tomorrow. Not run here: before 10:00 London the
  # forecast step refuses to run, so start it by hand after that, or let the schedule do it.
  gc run jobs deploy "${LIVE_JOB}" --image "${IMAGE}:${TAG}" --region "${REGION}" \
    --command python --args=-m,gb_price_sandbox.jobs.daily \
    --cpu 1 --memory 4Gi --task-timeout 30m --max-retries 1 \
    "${DATA_FLAGS[@]}" --set-env-vars "GBPS_DATA_DIR=/app/data,GBPS_GIT_SHA=${TAG}" \
    "${flags}"
  echo "Run it once now (after 10:00 London): gcloud --project ${PROJECT} run jobs execute ${LIVE_JOB} --region ${REGION} --wait"
}

schedule_job() {  # <run job> <schedule>
  local uri="https://run.googleapis.com/v2/projects/${PROJECT}/locations/${REGION}/jobs/$1:run"
  local verb=create
  gc scheduler jobs describe "$1-daily" --location "${REGION}" >/dev/null 2>&1 && verb=update
  gc scheduler jobs "${verb}" http "$1-daily" --location "${REGION}" \
    --schedule "$2" --time-zone "Europe/London" --http-method POST --uri "${uri}" \
    --oauth-service-account-email "${SA}"
}

schedule() {
  schedule_job "${JOB}" "${SCHEDULE}"
  schedule_job "${LIVE_JOB}" "${LIVE_SCHEDULE}"
}

trigger() {
  # Two runs the first time. Run 1 creates a GitHub connection and prints a link: open it,
  # authorise Cloud Build and install its GitHub app on this repo. Run 2 links the repo and
  # creates the trigger. Uses Cloud Build's second-generation GitHub connections.
  local remote owner_repo name agent stage
  remote="$(git remote get-url origin)"
  owner_repo="$(sed -E 's#^(git@github\.com:|https://github\.com/)##; s#\.git$##' <<<"${remote}")"
  name="${owner_repo#*/}"
  # Cloud Build keeps the GitHub token in Secret Manager, so its service agent needs access.
  agent="service-$(project_number)@gcp-sa-cloudbuild.iam.gserviceaccount.com"
  gc projects add-iam-policy-binding "${PROJECT}" \
    --member "serviceAccount:${agent}" --role roles/secretmanager.admin --condition None >/dev/null

  if ! gc builds connections describe "${GITHUB_CONNECTION}" --region "${REGION}" >/dev/null 2>&1; then
    gc builds connections create github "${GITHUB_CONNECTION}" --region "${REGION}"
  fi
  stage="$(gc builds connections describe "${GITHUB_CONNECTION}" --region "${REGION}" \
    --format 'value(installationState.stage)')"
  if [[ "${stage}" != COMPLETE ]]; then
    gc builds connections describe "${GITHUB_CONNECTION}" --region "${REGION}" \
      --format 'value(installationState.actionUri)'
    echo "Open the link above, authorise and install the Cloud Build app on ${owner_repo}," >&2
    echo "then run the trigger step again." >&2
    exit 1
  fi

  gc builds repositories describe "${name}" --connection "${GITHUB_CONNECTION}" \
    --region "${REGION}" >/dev/null 2>&1 \
    || gc builds repositories create "${name}" --connection "${GITHUB_CONNECTION}" \
      --region "${REGION}" --remote-uri "https://github.com/${owner_repo}.git"
  local verb=create
  gc builds triggers describe "${TRIGGER}" --region "${REGION}" >/dev/null 2>&1 && verb=update
  local flags=(
    --region "${REGION}" --branch-pattern '^main$' --build-config deploy/cloudbuild.yaml
    --service-account "projects/${PROJECT}/serviceAccounts/$(build_sa)"
  )
  if [[ "${verb}" == create ]]; then
    gc builds triggers create github --name "${TRIGGER}" "${flags[@]}" \
      --repository "projects/${PROJECT}/locations/${REGION}/connections/${GITHUB_CONNECTION}/repositories/${name}" \
      --description "Build and deploy on every push to main"
  else
    gc builds triggers update github "${TRIGGER}" "${flags[@]}"
  fi
  echo "Done: every push to main now deploys. Watch builds: gcloud --project ${PROJECT} builds list --region ${REGION}"
}

images() {
  gc artifacts docker images list "${IMAGE}" --include-tags --sort-by ~CREATE_TIME \
    --format 'table(tags.list():label=TAGS, createTime.date("%Y-%m-%d %H:%M"):label=BUILT)'
}

rollback() {
  [[ -n "${TAG_GIVEN}" ]] || { echo "Set TAG to the commit to roll back to (see: images)" >&2; exit 1; }
  require_image
  # Swaps only the image: every other setting stays. The database isn't rolled back, which is
  # fine while migrations only add things. The live job finds that commit's registered models
  # again (same fingerprint), so it doesn't retrain.
  gc run services update "${SERVICE}" --region "${REGION}" --image "${IMAGE}:${TAG}"
  gc run jobs update "${JOB}" --region "${REGION}" --image "${IMAGE}:${TAG}"
  gc run jobs update "${LIVE_JOB}" --region "${REGION}" --image "${IMAGE}:${TAG}" \
    --update-env-vars "GBPS_GIT_SHA=${TAG}"
}

[[ $# -gt 0 ]] || { sed -n '2,24p' "$0"; exit 1; }
for step in "$@"; do
  case "${step}" in
    setup | secret | seed | build | service | job | live | schedule | trigger | images | rollback)
      "${step}" ;;
    all) setup; secret; seed; build; service; job; live; schedule ;;
    *) echo "unknown step: ${step}" >&2; exit 1 ;;
  esac
done
