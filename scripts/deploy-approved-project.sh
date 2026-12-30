#!/usr/bin/env bash
set -Eeuo pipefail

# Deploy an approved SageMaker model package.
# This script creates or updates a separate project endpoint.

PACKAGE_ARN="${1:?Usage: deploy-approved-project.sh MODEL_PACKAGE_ARN}"
ENDPOINT_NAME="${ENDPOINT_NAME:-asir-complaint-classifier-endpoint}"
EXECUTION_ROLE_ARN="${AWS_MODEL_EXECUTION_ROLE_ARN:?Set AWS_MODEL_EXECUTION_ROLE_ARN}"
INSTANCE_TYPE="${INSTANCE_TYPE:-ml.t2.medium}"
EXPECTED_VERSION="${EXPECTED_VERSION:-processing-v3}"
AWS_REGION="${AWS_REGION:-ap-south-1}"
EXPECTED_ACCOUNT="341119090970"

export AWS_PAGER=""

RESPONSE_FILE=""
PREVIOUS_CONFIG=""
DEPLOYMENT_STARTED=0

cleanup() {
  if [[ -n "$RESPONSE_FILE" ]]; then
    rm -f "$RESPONSE_FILE"
  fi
}

rollback() {
  status=$?

  # Prevent recursive EXIT handling.
  trap - EXIT

  if [[ "$status" -ne 0 && "$DEPLOYMENT_STARTED" -eq 1 ]]; then
    echo "Deployment failed."

    if [[ -n "$PREVIOUS_CONFIG" && "$PREVIOUS_CONFIG" != "None" ]]; then
      echo "Requesting rollback to previous endpoint configuration..."

      aws sagemaker update-endpoint \
        --endpoint-name "$ENDPOINT_NAME" \
        --endpoint-config-name "$PREVIOUS_CONFIG" \
        --region "$AWS_REGION" || true

      echo "Rollback requested. Verify endpoint status and inference."
    else
      echo "First deployment failed. No previous endpoint exists."
      echo "Created AWS resources may require manual cleanup."
    fi
  fi

  cleanup
  exit "$status"
}

trap rollback EXIT

echo "Checking AWS identity..."

ACCOUNT_ID=$(aws sts get-caller-identity
  --region "$AWS_REGION"
  --query Account
  --output text)

if [[ "$ACCOUNT_ID" != "$EXPECTED_ACCOUNT" ]]; then
  echo "Wrong AWS account: $ACCOUNT_ID" >&2
  exit 1
fi

echo "Checking approved model package..."

PACKAGE_DETAILS=$(aws sagemaker describe-model-package
  --model-package-name "$PACKAGE_ARN"
  --region "$AWS_REGION"
  --output json)

PACKAGE_STATUS=$(python3 -c
  'import json,sys; print(json.load(sys.stdin)["ModelPackageStatus"])'
  <<< "$PACKAGE_DETAILS")

APPROVAL_STATUS=$(python3 -c
  'import json,sys; print(json.load(sys.stdin)["ModelApprovalStatus"])'
  <<< "$PACKAGE_DETAILS")

RELEASE_VERSION=$(python3 -c
  'import json,sys; print(json.load(sys.stdin).get("CustomerMetadataProperties",{}).get("ReleaseVersion",""))'
  <<< "$PACKAGE_DETAILS")

if [[ "$PACKAGE_STATUS" != "Completed" ]]; then
  echo "Package is not Completed." >&2
  exit 1
fi

if [[ "$APPROVAL_STATUS" != "Approved" ]]; then
  echo "Package is not Approved." >&2
  exit 1
fi

if [[ "$RELEASE_VERSION" != "$EXPECTED_VERSION" ]]; then
  echo "Unexpected release version: $RELEASE_VERSION" >&2
  exit 1
fi

echo "Approved package verified: $RELEASE_VERSION"

ROLE_ACCOUNT=$(echo "$EXECUTION_ROLE_ARN" | cut -d: -f5)

if [[ "$ROLE_ACCOUNT" != "$EXPECTED_ACCOUNT" ]]; then
  echo "Execution role belongs to the wrong AWS account." >&2
  exit 1
fi

RELEASE_ID="${RELEASE_VERSION}-$(date -u +%Y%m%d%H%M%S)"
MODEL_NAME="${ENDPOINT_NAME}-${RELEASE_ID}"
CONFIG_NAME="${ENDPOINT_NAME}-${RELEASE_ID}-config"

echo "Checking whether the project endpoint already exists..."

if aws sagemaker describe-endpoint
  --endpoint-name "$ENDPOINT_NAME"
  --region "$AWS_REGION" >/dev/null 2>&1; then

  PREVIOUS_CONFIG=$(aws sagemaker describe-endpoint
    --endpoint-name "$ENDPOINT_NAME"
    --region "$AWS_REGION"
    --query EndpointConfigName
    --output text)

  echo "Existing endpoint found."
  echo "Previous configuration: $PREVIOUS_CONFIG"
else
  echo "No existing project endpoint found."
fi

echo "Creating SageMaker model..."

aws sagemaker create-model
  --model-name "$MODEL_NAME"
  --execution-role-arn "$EXECUTION_ROLE_ARN"
  --primary-container "ModelPackageName=$PACKAGE_ARN"
  --region "$AWS_REGION"

echo "Creating endpoint configuration..."

aws sagemaker create-endpoint-config
  --endpoint-config-name "$CONFIG_NAME"
  --production-variants
  "VariantName=AllTraffic,ModelName=$MODEL_NAME,InitialInstanceCount=1,InstanceType=$INSTANCE_TYPE"
  --region "$AWS_REGION"

DEPLOYMENT_STARTED=1

if [[ -n "$PREVIOUS_CONFIG" && "$PREVIOUS_CONFIG" != "None" ]]; then
  echo "Updating existing project endpoint..."

  aws sagemaker update-endpoint
    --endpoint-name "$ENDPOINT_NAME"
    --endpoint-config-name "$CONFIG_NAME"
    --region "$AWS_REGION"
else
  echo "Creating new project endpoint..."

  aws sagemaker create-endpoint
    --endpoint-name "$ENDPOINT_NAME"
    --endpoint-config-name "$CONFIG_NAME"
    --region "$AWS_REGION"
fi

echo "Waiting for endpoint to become InService..."

aws sagemaker wait endpoint-in-service
  --endpoint-name "$ENDPOINT_NAME"
  --region "$AWS_REGION"

echo "Testing authenticated inference..."

RESPONSE_FILE=$(mktemp)

aws sagemaker-runtime invoke-endpoint
  --endpoint-name "$ENDPOINT_NAME"
  --content-type application/json
  --body '{"message":"I was charged twice for my subscription and need a refund."}'
  "$RESPONSE_FILE"
  --region "$AWS_REGION" >/dev/null

python3 - "$RESPONSE_FILE" "$EXPECTED_VERSION" <<'PY'
import json
import sys

with open(sys.argv[1], encoding="utf-8") as f:
    response = json.load(f)

expected_version = sys.argv[2]

assert response.get("modelVersion") == expected_version, (
    f"Unexpected model version: {response.get('modelVersion')}"
)

assert isinstance(response.get("category"), str) and response["category"], (
    "Missing predicted category"
)

assert isinstance(response.get("score"), (int, float)), (
    "Missing prediction score"
)

print(json.dumps(response, indent=2))
print("Inference verification passed.")
PY

echo "Deployment and inference verification successful."
echo "Endpoint: $ENDPOINT_NAME"
echo "Model version: $EXPECTED_VERSION"

DEPLOYMENT_STARTED=0
