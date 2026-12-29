import json
import unittest
from unittest.mock import patch

from botocore.exceptions import EndpointConnectionError

import src.bedrock_analyzer as analyzer


# ==================================================
# Test data
# ==================================================

VALID_CLASSIFICATION = {
    "category": "billing",
    "score": 0.5,
    "modelVersion": "processing-v3",
}

VALID_ANALYSIS = {
    "sentiment": "negative",
    "urgency": "high",
    "piiDetected": False,
    "summary": "Customer requests a refund.",
    "recommendedAction": "Review the billing issue.",
}


# ==================================================
# Fake Bedrock client
# ==================================================

class FakeBedrockClient:

    def __init__(
        self,
        response=None,
        input_action="NONE",
        output_action="NONE",
    ):
        self.response = response
        self.input_action = input_action
        self.output_action = output_action
        self.guardrail_calls = []

    def apply_guardrail(self, **kwargs):
        source = kwargs["source"]
        self.guardrail_calls.append(source)

        action = (
            self.input_action
            if source == "INPUT"
            else self.output_action
        )

        return {"action": action}

    def converse(self, **kwargs):
        return self.response


def valid_response():
    return {
        "output": {
            "message": {
                "content": [
                    {"text": json.dumps(VALID_ANALYSIS)}
                ]
            }
        },
        "usage": {"totalTokens": 10},
    }


# ==================================================
# Bedrock analyzer tests
# ==================================================

class BedrockAnalyzerTests(unittest.TestCase):

    def setUp(self):
        self.client = FakeBedrockClient(
            response=valid_response()
        )

        self.client_patch = patch.object(
            analyzer,
            "create_client",
            return_value=self.client,
        )
        self.client_patch.start()

        self.guardrail_patch = patch.object(
            analyzer,
            "GUARDRAIL_ID",
            "test-guardrail",
        )
        self.guardrail_patch.start()

    def tearDown(self):
        patch.stopall()

    # ----------------------------------------------
    # 1. Successful processing
    # ----------------------------------------------

    def test_successful_analysis(self):
        result = analyzer.analyze_complaint(
            "I was charged twice.",
            VALID_CLASSIFICATION,
        )

        self.assertEqual(result["status"], "SUCCESS")
        self.assertEqual(
            result["classification"],
            VALID_CLASSIFICATION,
        )
        self.assertEqual(
            result["analysis"],
            VALID_ANALYSIS,
        )
        self.assertEqual(
            self.client.guardrail_calls,
            ["INPUT", "OUTPUT"],
        )

    # ----------------------------------------------
    # 2. Model response validation
    # ----------------------------------------------

    def test_invalid_sentiment(self):
        bad = dict(VALID_ANALYSIS, sentiment="angry")
        self.client.response = {
            "output": {
                "message": {
                    "content": [
                        {"text": json.dumps(bad)}
                    ]
                }
            }
        }

        result = analyzer.analyze_complaint(
            "Test complaint",
            VALID_CLASSIFICATION,
        )

        self.assertEqual(
            result["status"],
            "ENRICHMENT_FAILED",
        )
        self.assertEqual(
            result["error"],
            "Invalid sentiment value.",
        )

    def test_invalid_urgency(self):
        bad = dict(VALID_ANALYSIS, urgency="critical")
        self.client.response = {
            "output": {
                "message": {
                    "content": [
                        {"text": json.dumps(bad)}
                    ]
                }
            }
        }

        result = analyzer.analyze_complaint(
            "Test complaint",
            VALID_CLASSIFICATION,
        )

        self.assertEqual(
            result["status"],
            "ENRICHMENT_FAILED",
        )
        self.assertEqual(
            result["error"],
            "Invalid urgency value.",
        )

    def test_invalid_json(self):
        self.client.response = {
            "output": {
                "message": {
                    "content": [
                        {"text": "not JSON"}
                    ]
                }
            }
        }

        result = analyzer.analyze_complaint(
            "Test complaint",
            VALID_CLASSIFICATION,
        )

        self.assertEqual(
            result["status"],
            "ENRICHMENT_FAILED",
        )
        self.assertIn(
            "Expecting value",
            result["error"],
        )

    def test_unexpected_response(self):
        self.client.response = {
            "unexpected": "response"
        }

        result = analyzer.analyze_complaint(
            "Test complaint",
            VALID_CLASSIFICATION,
        )

        self.assertEqual(
            result["status"],
            "ENRICHMENT_FAILED",
        )
        self.assertIn(
            "output",
            result["error"],
        )

    def test_invalid_pii_detected(self):
        bad = dict(
            VALID_ANALYSIS,
            piiDetected="false",
        )

        with self.assertRaises(analyzer.AnalysisError):
            analyzer.validate_analysis(bad)

    def test_empty_summary(self):
        bad = dict(
            VALID_ANALYSIS,
            summary="",
        )

        with self.assertRaises(analyzer.AnalysisError):
            analyzer.validate_analysis(bad)

    def test_summary_over_30_words(self):
        bad = dict(
            VALID_ANALYSIS,
            summary="word " * 31,
        )

        with self.assertRaises(analyzer.AnalysisError):
            analyzer.validate_analysis(bad)

    def test_empty_recommended_action(self):
        bad = dict(
            VALID_ANALYSIS,
            recommendedAction="",
        )

        with self.assertRaises(analyzer.AnalysisError):
            analyzer.validate_analysis(bad)

    def test_recommended_action_over_20_words(self):
        bad = dict(
            VALID_ANALYSIS,
            recommendedAction="word " * 21,
        )

        with self.assertRaises(analyzer.AnalysisError):
            analyzer.validate_analysis(bad)

    def test_missing_analysis_field(self):
        bad = dict(VALID_ANALYSIS)
        del bad["summary"]

        with self.assertRaises(analyzer.AnalysisError):
            analyzer.validate_analysis(bad)

    def test_analysis_not_dictionary(self):
        with self.assertRaises(analyzer.AnalysisError):
            analyzer.validate_analysis([])

    # ----------------------------------------------
    # 3. Guardrail tests
    # ----------------------------------------------

    def test_input_guardrail_blocks(self):
        self.client.input_action = "BLOCK"

        result = analyzer.analyze_complaint(
            "Test complaint",
            VALID_CLASSIFICATION,
        )

        self.assertEqual(
            result["status"],
            "ENRICHMENT_FAILED",
        )
        self.assertEqual(
            result["error"],
            "Guardrail blocked input content.",
        )
        self.assertEqual(
            self.client.guardrail_calls,
            ["INPUT"],
        )

    def test_output_guardrail_blocks(self):
        self.client.output_action = "BLOCK"

        result = analyzer.analyze_complaint(
            "Test complaint",
            VALID_CLASSIFICATION,
        )

        self.assertEqual(
            result["status"],
            "ENRICHMENT_FAILED",
        )
        self.assertEqual(
            result["error"],
            "Guardrail blocked output content.",
        )
        self.assertEqual(
            self.client.guardrail_calls,
            ["INPUT", "OUTPUT"],
        )

    def test_missing_guardrail_id(self):
        with patch.object(
            analyzer,
            "GUARDRAIL_ID",
            None,
        ):
            with self.assertRaises(analyzer.AnalysisError):
                analyzer.screen_text(
                    self.client,
                    "Test",
                    "INPUT",
                )

    def test_invalid_guardrail_source(self):
        with self.assertRaises(analyzer.AnalysisError):
            analyzer.screen_text(
                self.client,
                "Test",
                "INVALID",
            )

    # ----------------------------------------------
    # 4. Classification input validation
    # ----------------------------------------------

    def test_invalid_classification_category(self):
        invalid = dict(
            VALID_CLASSIFICATION,
            category=[],
        )

        with self.assertRaises(ValueError):
            analyzer.analyze_complaint(
                "Test complaint",
                invalid,
            )

    def test_invalid_classification_score(self):
        invalid = dict(
            VALID_CLASSIFICATION,
            score=float("nan"),
        )

        with self.assertRaises(ValueError):
            analyzer.analyze_complaint(
                "Test complaint",
                invalid,
            )

    def test_invalid_boolean_score(self):
        invalid = dict(
            VALID_CLASSIFICATION,
            score=True,
        )

        with self.assertRaises(ValueError):
            analyzer.analyze_complaint(
                "Test complaint",
                invalid,
            )

    def test_infinite_score(self):
        invalid = dict(
            VALID_CLASSIFICATION,
            score=float("inf"),
        )

        with self.assertRaises(ValueError):
            analyzer.analyze_complaint(
                "Test complaint",
                invalid,
            )

    def test_invalid_model_version(self):
        invalid = dict(
            VALID_CLASSIFICATION,
            modelVersion=[],
        )

        with self.assertRaises(ValueError):
            analyzer.analyze_complaint(
                "Test complaint",
                invalid,
            )

    def test_empty_complaint(self):
        with self.assertRaises(ValueError):
            analyzer.analyze_complaint(
                "",
                VALID_CLASSIFICATION,
            )

    def test_classification_not_dictionary(self):
        with self.assertRaises(ValueError):
            analyzer.analyze_complaint(
                "Test complaint",
                [],
            )

    def test_missing_classification_field(self):
        invalid = dict(VALID_CLASSIFICATION)
        del invalid["modelVersion"]

        with self.assertRaises(ValueError):
            analyzer.analyze_complaint(
                "Test complaint",
                invalid,
            )

    # ----------------------------------------------
    # 5. Failure handling
    # ----------------------------------------------

    def test_connection_failure(self):
        with patch.object(
            analyzer,
            "create_client",
            side_effect=EndpointConnectionError(
                endpoint_url="https://example.invalid"
            ),
        ):
            result = analyzer.analyze_complaint(
                "Test complaint",
                VALID_CLASSIFICATION,
            )

        self.assertEqual(
            result["status"],
            "ENRICHMENT_FAILED",
        )
        self.assertEqual(
            result["classification"],
            VALID_CLASSIFICATION,
        )
        self.assertIsNone(result["analysis"])

    def test_missing_prompt_file(self):
        missing_path = (
            analyzer.PROMPT_PATH.parent
            / "missing-test.txt"
        )

        with patch.object(
            analyzer,
            "PROMPT_PATH",
            missing_path,
        ):
            result = analyzer.analyze_complaint(
                "Test complaint",
                VALID_CLASSIFICATION,
            )

        self.assertEqual(
            result["status"],
            "ENRICHMENT_FAILED",
        )
        self.assertIn(
            "missing-test.txt",
            result["error"],
        )

    # ----------------------------------------------
    # 6. AWS client creation
    # ----------------------------------------------

    def test_create_client(self):
        # Remove the create_client mock from setUp.
        self.client_patch.stop()

        with patch.object(
            analyzer.boto3,
            "Session",
        ) as mock_session:

            analyzer.create_client()

            mock_session.assert_called_once_with(
                region_name=analyzer.REGION
            )

            mock_session.return_value.client.assert_called_once_with(
                "bedrock-runtime"
            )


if __name__ == "__main__":
    unittest.main(verbosity=2)
