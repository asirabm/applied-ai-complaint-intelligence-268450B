# AI-Powered Customer Complaint Intelligence

## Project Overview

This project was developed for the Advanced Deep Learning module of the MSc in Data Science and AI programme at the University of Moratuwa.

The system combines machine learning and generative AI to analyse customer complaints. Amazon SageMaker predicts the complaint category, while Amazon Bedrock Nova Lite analyses sentiment, urgency, key information and recommended actions.

Amazon Bedrock Guardrails screen both input complaints and generated responses.

## Technologies

- Python and Scikit-learn
- Docker
- Amazon SageMaker
- Amazon Bedrock Nova Lite
- Amazon Bedrock Guardrails
- Amazon ECR and Amazon S3
- AWS CLI

## Main Features

- Classifies complaints into Billing, Delivery, Service and Technical categories.
- Trains and evaluates the classification model using SageMaker Processing Jobs.
- Uses a SageMaker Pipeline for model evaluation and registration.
- Generates complaint summaries and recommended actions using Nova Lite.
- Screens input and output content using Bedrock Guardrails.
- Includes automated unit tests.

## Project Structure

- `src/` - Application source code and Bedrock prompt.
- `tests/` - Automated unit tests.
- `scripts/` - SageMaker pipeline definition.
- `data/` - Synthetic complaint dataset.
- `pipeline-processing.yaml` - SageMaker pipeline infrastructure.
- `Dockerfile` - Training and serving container definitions.

## Running Tests

```cmd
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

## Note

This is an academic demonstration developed using a small synthetic dataset. It is not intended for production use.

## Author

**A.M. Asir**