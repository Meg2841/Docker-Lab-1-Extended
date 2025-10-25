# MLOps Docker Lab 1 — Extended Version

This project is an extension of Docker Lab 1 from the MLOps repository.
This version extends that concept into a machine learning API trained, containerized, and deployed using Flask and Docker.

## Overview

This lab builds a Dockerized machine learning application that:
- Trains a classification model using scikit-learn  
- Serves predictions via a Flask REST API  
- Accepts JSON input for predictions  
- Returns structured model outputs (predicted class, probabilities, target names)

## Project Structure
Lab1/
├── src/
│ ├── app.py
│ ├── train.py
├── Dockerfile
├── requirements.txt
├── sample.json
└── ReadMe.md

## Dependencies

The following Python libraries are used:
- flask
- scikit-learn
- joblib
- pandas

These are installed automatically when the Docker image is built.

## Build and Run Instructions

### 1. Build the Docker image
docker build -t mlops-lab1-api:v1 .
### 2. Run the Docker container
docker run -p 5000:5000 mlops-lab1-api:v1
You should see:
Running on all addresses (0.0.0.0)

Running on http://127.0.0.1:5000


## Testing the API

Open a new terminal window while keeping the container running.

### 1. Check if the API is healthy
Invoke-RestMethod -Method GET -Uri "http://localhost:5000/health"
### 2. Check model schema
Invoke-RestMethod -Method GET -Uri "http://localhost:5000/schema"
### To run sample data: 
$body = Get-Content -Raw -Path .\sample.json
Invoke-RestMethod -Method POST -Uri "http://localhost:5000/predict" -ContentType "application/json" -Body $body


