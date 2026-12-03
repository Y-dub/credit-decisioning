#!/usr/bin/env bash
# Build the API image with Cloud Build and deploy it to Cloud Run.
#
#   PROJECT_ID=my-project ./deploy/cloud-run/deploy.sh
#
# Optional: REGION (default europe-west2, London), SERVICE (default credit-decision-api).
set -euo pipefail

: "${PROJECT_ID:?Set PROJECT_ID to your Google Cloud project id}"
REGION="${REGION:-europe-west2}"
SERVICE="${SERVICE:-credit-decision-api}"
REPO="${REPO:-credit-decisioning}"
IMAGE="${REGION}-docker.pkg.dev/${PROJECT_ID}/${REPO}/${SERVICE}:$(date +%Y%m%d-%H%M%S)"

command -v gcloud >/dev/null || { echo "Install the gcloud CLI first: https://cloud.google.com/sdk/docs/install"; exit 1; }
cd "$(dirname "$0")/../.."
test -f artefacts/model.json || { echo "artefacts/model.json missing: run python run_pipeline.py first"; exit 1; }

echo "==> Enabling APIs"
gcloud services enable run.googleapis.com cloudbuild.googleapis.com artifactregistry.googleapis.com \
  --project "$PROJECT_ID"

echo "==> Artifact Registry repository"
gcloud artifacts repositories describe "$REPO" --location "$REGION" --project "$PROJECT_ID" >/dev/null 2>&1 ||
  gcloud artifacts repositories create "$REPO" --repository-format docker --location "$REGION" \
    --project "$PROJECT_ID" --description "Credit decision API images"

echo "==> Build permissions"
# New projects run Cloud Build as the default compute service account, which has no build roles.
PROJECT_NUMBER=$(gcloud projects describe "$PROJECT_ID" --format 'value(projectNumber)')
gcloud projects add-iam-policy-binding "$PROJECT_ID" \
  --member "serviceAccount:${PROJECT_NUMBER}-compute@developer.gserviceaccount.com" \
  --role roles/cloudbuild.builds.builder --condition None --quiet >/dev/null

echo "==> Building $IMAGE"
gcloud builds submit --project "$PROJECT_ID" --region "$REGION" --tag "$IMAGE" .

echo "==> Deploying to Cloud Run ($REGION)"
gcloud run deploy "$SERVICE" --project "$PROJECT_ID" --region "$REGION" --image "$IMAGE" \
  --memory 512Mi --cpu 1 --min-instances 0 --max-instances 2 --concurrency 40 --timeout 60 \
  --allow-unauthenticated

URL=$(gcloud run services describe "$SERVICE" --project "$PROJECT_ID" --region "$REGION" --format 'value(status.url)')
echo "==> Live at $URL"
curl -fsS "$URL/health" && echo
