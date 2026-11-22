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

'''
mermaid

flowchart LR
  A["Load Data"] --> B["Data Cleaning and Pre-processing"]
  B --> C["Model Selection and Training"]
  C --> D["Hyperparameter Tuning"]
  D --> E["Model Evaluation"]
  E --> F["Model Serialisation"]
  F --> G["Build FastAPI"]
  G --> H["Dockerisation"]
  H --> I["Test API Endpoints"]

'''



