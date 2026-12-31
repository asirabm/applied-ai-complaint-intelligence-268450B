# AI-Powered Customer Complaint Intelligence
## Project Overview
This project was developed for the Advanced Deep Learning module of the Master in Data Science and AI programme at the University of Moratuwa.
The system uses machine learning and generative AI to analyse complines which made by customers. Amazon SageMaker classifies customer complines, and Amazon Bedrock Nova Lite analyses sentiment, urgency and recommended actions.
Also Amazon Bedrock Guardrails check inputs and outputs to improve safety.
## Technologies
- Python and Scikit-learn
- Docker
- Amazon SageMaker
- AWS Lambda
- Amazon Bedrock Nova Lite
- Amazon Bedrock Guardrails
- Amazon ECR and S3
- GitHub Actions
## Main Features
- Classifies customer complaints into Billing, Delivery, service and technical.
- Trains and evaluates  model using SageMaker.
- Registers model through a SageMaker Pipeline.
- Uses Lambda function to connect SageMaker and Bedrock.
- Analyses sentiment, urgency and recommended actions.
- Checks inputs and outputs using Bedrock Guardrails.
- Includes automated tests and CI/CD workflows.

## Model Results
- Dataset: 64 complaints.
- Test accuracy: 81.25%.
- Billing recall: 50%.
- A stricter quality-gate test was also completed.
## Project Structure
- src/ - Application source code.
- tests/ - Automated tests.
- scripts/ - Pipeline and supporting scripts.
- data/ - Synthetic complaint dataset.
- pipeline-processing.yaml - Pipeline configuration.
- Dockerfile - Container configuration.
- .github/workflows/ - GitHub Actions workflows.
## Running Tests
.venv\Scripts\activate
python -m unittest discover -s tests -v
## Note
This is an academic project using a small synthetic dataset. It is not intended for production use. The CD deployment workflow is still being verified.
## Author
### A.M. Asir

