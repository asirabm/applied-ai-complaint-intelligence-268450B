import json
import os
import boto3

from bedrock_analyzer import analyze_complaint

sagemaker_runtime = boto3.client("sagemaker-runtime")

ENDPOINT_NAME = os.environ["SAGEMAKER_ENDPOINT_NAME"]


def lambda_handler(event, context):
    try:
        body = event.get("body", event)

        if isinstance(body, str):
            body = json.loads(body)

        message = body.get("message", "").strip()

        if not message:
            return {
                "statusCode": 400,
                "body": json.dumps({"error": "Complaint message is required"})
            }

        if len(message) > 4000:
            return {
                "statusCode": 400,
                "body": json.dumps({"error": "Complaint message is too long"})
            }

        response = sagemaker_runtime.invoke_endpoint(
            EndpointName=ENDPOINT_NAME,
            ContentType="application/json",
            Accept="application/json",
            Body=json.dumps({"message": message}).encode("utf-8")
        )

        classification = json.loads(
            response["Body"].read().decode("utf-8")
        )

        analysis_result = analyze_complaint(message, classification)

        return {
            "statusCode": 200,
            "headers": {"Content-Type": "application/json"},
            "body": json.dumps(analysis_result)
        }

    except Exception:
        return {
            "statusCode": 500,
            "headers": {"Content-Type": "application/json"},
            "body": json.dumps({
                "error": "Complaint processing failed"
            })
        }