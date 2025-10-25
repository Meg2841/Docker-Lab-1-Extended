# Use a slim Python image
FROM python:3.10-slim

# Install build dependencies for scikit-learn
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    python3-dev \
    && rm -rf /var/lib/apt/lists/*

# Set the working directory
WORKDIR /app

# Copy requirements first for better caching
COPY requirements.txt /app/requirements.txt

# Upgrade pip and install Python dependencies
RUN pip install --upgrade pip && pip install --no-cache-dir -r requirements.txt

# Copy all source code
COPY src/ /app/

# Create model directory
RUN mkdir -p /app/model

# Expose Flask port
EXPOSE 5000

# Run Flask app
CMD ["python", "app.py"]
