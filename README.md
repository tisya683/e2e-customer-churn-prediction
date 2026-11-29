# customer churn prediction model

This project was mainly to familiarise myself with building a RESTful API and understanding containerisation. 
Previously, when I was trying to deploy the Streamlit application I had created during my internship, I realised that my colleagues didn't have Python installed on their computers and couldn't access the application. My workaround was to use a batch script and include a Python 3.11 installation in it. 
However, I later discovered that Docker could be used to containerise both packages and the programming language itself.

In addition, I wanted to learn how to deploy my trained ML model so that it could be used in an actual application instead of just living in my Jupyter notebook which was how I came across FastAPI. 
All in all, this project was intended to help me learn how to use FastAPI and Docker.

## Table of Contents
* Dataset Used
* Overview of Project
* Challenges
* Areas for Improvement
* Tech Stack

## Dataset Used 

The dataset I used was the IBM Telco Customer Churn: https://community.ibm.com/community/user/blogs/steven-macko/2019/07/11/telco-customer-churn-1113

The raw data contains 7043 rows (customers) and 21 columns (features).The “Churn” column is our target.

## Overview of Project

```mermaid
flowchart LR
  A["Load Data"] --> B["Data Cleaning and Pre-processing"]
  B --> C["Model Selection and Training"]
  C --> D["Hyperparameter Tuning"]
  D --> E["Model Evaluation"]
  E --> F["Model Serialisation"]
  F --> G["Build FastAPI"]
  G --> H["Dockerisation"]
  H --> I["Test API Endpoints"]
```

After cleaning and preprocessing the data, I tested 3 different models: logistic regression, SVM and XGBoost. The evaluation metrics used were . Logistic Regression had the best performance and. After serialising the model i then built the FastAPI backend and then the pytests for the FastAPI. After the tests ran sucessfully I created the dockerfile and built the docker image. After which I tested if I was able to run the application on the docker continer 


## Challenges 

**Decoupling MLflow from Deployment**

One of the challenges I encountered was deploying the best-performing model from MLflow within Docker. Initially, I considered using the MLflow Model Registry URI to load the model directly into my FastAPI application. However, this introduced a dependency on my locally hosted MLflow tracking server, making the application less portable.

To address this, I exported the best-performing model and its preprocessing pipeline as serialised artefacts within the project repository. This allowed FastAPI to load the model directly from the local directory, removing the need for the Docker container to communicate with my local MLflow server during inference.

## Areas for improvement

Serialising the model means that if I were to retrain it, I would have to manually export the best-performing model again. To overcome this, I could implement a CI/CD pipeline that automatically retrains the model, selects the best-performing run from MLflow, exports the artefacts, and rebuilds the Docker image.

## How to Use

### Prerequisites
- [Docker Desktop](https://www.docker.com/products/docker-desktop/)

1. Clone the repository
```bash
git clone <repository-url>
cd <repository-folder>
```

2. Build the Docker image
```bash
docker build -t churn-prediction-api .
```

3. Run the application
```bash
docker run -p 8000:8000 churn-prediction-api
```

4. Once the container is running, access the API documentation at:

`http://localhost:8000/docs`

5. Use the interactive Swagger UI to test the available API endpoints

## Tech Stack
* Language: Python 
* Data Processing: Pandas, NumPy
* Machine Learning: Scikit-learn, XGBoost
* Experiment Tracking: MLflow
* API Development: FastAPI
* Testing: Pytest
* Containerisation: Docker


