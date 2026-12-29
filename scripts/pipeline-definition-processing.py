
"""Create a SageMaker pipeline using Processing Jobs for training and evaluation."""

import json
import sys


if len(sys.argv) != 11:
    raise SystemExit(
        "Usage: python pipeline-definition-processing.py "
        "BUCKET DATASET_URI TRAINING_IMAGE SERVING_IMAGE JOB_ROLE "
        "PACKAGE_GROUP VERSION TRAINING_TYPE EVALUATION_TYPE SERVING_TYPE"
    )

(
    bucket,
    dataset_uri,
    training_image,
    serving_image,
    job_role,
    package_group,
    version,
    training_type,
    evaluation_type,
    serving_type,
) = sys.argv[1:]


# Create an S3 prefix unique to each pipeline execution.
training_prefix = {
    "Std:Join": {
        "On": "/",
        "Values": [
            f"s3://{bucket}/training-output",
            {"Get": "Execution.PipelineExecutionId"},
        ],
    }
}

model_uri = {
    "Std:Join": {
        "On": "/",
        "Values": [training_prefix, "model.tar.gz"],
    }
}

report_prefix = {
    "Std:Join": {
        "On": "/",
        "Values": [
            f"s3://{bucket}/evaluation-output",
            {"Get": "Execution.PipelineExecutionId"},
        ],
    }
}

report_uri = {
    "Std:Join": {
        "On": "/",
        "Values": [report_prefix, "evaluation.json"],
    }
}


def processing_input(name, uri):
    return {
        "InputName": name,
        "S3Input": {
            "S3Uri": uri,
            "LocalPath": f"/opt/ml/processing/{name}",
            "S3DataType": "S3Prefix",
            "S3InputMode": "File",
            "S3DataDistributionType": "FullyReplicated",
        },
    }


def processing_output(name, uri, local_path):
    return {
        "OutputName": name,
        "S3Output": {
            "S3Uri": uri,
            "LocalPath": local_path,
            "S3UploadMode": "EndOfJob",
        },
    }


# Stage 1: Train the custom complaint classification model.
training = {
    "Name": "TrainModel",
    "Type": "Processing",
    "Arguments": {
        "RoleArn": job_role,
        "AppSpecification": {
            "ImageUri": training_image,
            "ContainerEntrypoint": [
                "python",
                "/opt/program/train.py",
            ],
        },
        "ProcessingInputs": [
            processing_input("input", dataset_uri),
        ],
        "ProcessingResources": {
            "ClusterConfig": {
                "InstanceCount": 1,
                "InstanceType": training_type,
                "VolumeSizeInGB": 10,
            }
        },
        "ProcessingOutputConfig": {
            "Outputs": [
                processing_output(
                    "model",
                    training_prefix,
                    "/opt/ml/processing/output",
                )
            ]
        },
        "Environment": {
            "WORKSHOP_DATA_PATH": (
                "/opt/ml/processing/input/complaints.csv"
            ),
            "WORKSHOP_MODEL_DIR": "/opt/ml/processing/output",
            "WORKSHOP_MODEL_VERSION": version,
        },
        "NetworkConfig": {
            "EnableNetworkIsolation": True,
        },
        "StoppingCondition": {
            "MaxRuntimeInSeconds": 900,
        },
    },
}


# Stage 2: Evaluate the model produced by the training stage.
evaluation = {
    "Name": "EvaluateModel",
    "Type": "Processing",
    "DependsOn": ["TrainModel"],
    "PropertyFiles": [
        {
            "PropertyFileName": "EvaluationReport",
            "OutputName": "evaluation",
            "FilePath": "evaluation.json",
        }
    ],
    "Arguments": {
        "RoleArn": job_role,
        "AppSpecification": {
            "ImageUri": training_image,
            "ContainerEntrypoint": [
                "python",
                "/opt/program/evaluate.py",
            ],
            "ContainerArguments": [
                "--model",
                "/opt/ml/processing/model/model.tar.gz",
                "--data",
                "/opt/ml/processing/data/complaints.csv",
                "--report",
                "/opt/ml/processing/evaluation/evaluation.json",
            ],
        },
        "ProcessingInputs": [
            processing_input("model", training_prefix),
            processing_input("data", dataset_uri),
        ],
        "ProcessingResources": {
            "ClusterConfig": {
                "InstanceCount": 1,
                "InstanceType": evaluation_type,
                "VolumeSizeInGB": 10,
            }
        },
        "ProcessingOutputConfig": {
            "Outputs": [
                processing_output(
                    "evaluation",
                    report_prefix,
                    "/opt/ml/processing/evaluation",
                )
            ]
        },
        "NetworkConfig": {
            "EnableNetworkIsolation": True,
        },
        "StoppingCondition": {
            "MaxRuntimeInSeconds": 900,
        },
    },
}


# Stage 3: Register the model only when billing recall meets the threshold.
register = {
    "Name": "RegisterCandidate",
    "Type": "RegisterModel",
    "Arguments": {
        "ModelPackageGroupName": package_group,
        "ModelPackageDescription": (
            f"Processing pipeline release {version}"
        ),
        "ModelApprovalStatus": "PendingManualApproval",
        "SkipModelValidation": "All",
        "CustomerMetadataProperties": {
            "ReleaseVersion": version,
        },
        "InferenceSpecification": {
            "Containers": [
                {
                    "Image": serving_image,
                    "ModelDataUrl": model_uri,
                }
            ],
            "SupportedContentTypes": ["application/json"],
            "SupportedResponseMIMETypes": ["application/json"],
            "SupportedRealtimeInferenceInstanceTypes": [serving_type],
        },
        "ModelMetrics": {
            "ModelQuality": {
                "Statistics": {
                    "ContentType": "application/json",
                    "S3Uri": report_uri,
                }
            }
        },
    },
}


gate = {
    "Name": "CheckBillingRecall",
    "Type": "Condition",
    "Arguments": {
        "Conditions": [
            {
                "Type": "GreaterThanOrEqualTo",
                "LeftValue": {
                    "Std:JsonGet": {
                        "PropertyFile": {
                            "Get": (
                                "Steps.EvaluateModel."
                                "PropertyFiles.EvaluationReport"
                            )
                        },
                        "Path": (
                            "multiclass_classification_metrics."
                            "billing_recall.value"
                        ),
                    }
                },
                "RightValue": {
                    "Get": "Parameters.MinimumBillingRecall"
                },
            }
        ],
        "IfSteps": [register],
        "ElseSteps": [
            {
                "Name": "RejectBelowThreshold",
                "Type": "Fail",
                "Arguments": {
                    "ErrorMessage": (
                        "Billing recall is below the configured "
                        "quality gate."
                    )
                },
            }
        ],
    },
}


pipeline = {
    "Version": "2020-12-01",
    "Parameters": [
        {
            "Name": "MinimumBillingRecall",
            "Type": "Float",
            "DefaultValue": 0.50,
            "Description": (
                "Minimum acceptable recall for the billing category."
            ),
        }
    ],
    "Steps": [
        training,
        evaluation,
        gate,
    ],
}

print(json.dumps(pipeline, indent=2))