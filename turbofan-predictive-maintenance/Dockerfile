# Dockerfile for Turbofan RUL Prediction Dashboard
FROM python:3.12-slim

# Set working directory
WORKDIR /app/turbofan-predictive-maintenance

# Set environment variables
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

# Install system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    curl \
    && rm -rf /var/lib/apt/lists/*

# The build context is the repository root, because the dashboard uses ../portfolio_ui
# Copy requirements first for better caching
COPY turbofan-predictive-maintenance/requirements.txt .

# Install Python dependencies
RUN pip install --no-cache-dir -r requirements.txt

# Copy project files
COPY portfolio_ui /app/portfolio_ui
COPY turbofan-predictive-maintenance .

# Create necessary directories
RUN mkdir -p data/processed data/raw models results

# Expose Streamlit port
EXPOSE 8501

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=5s --retries=3 \
    CMD curl --fail http://localhost:8501/_stcore/health || exit 1

# Set the entry point to run Streamlit
ENTRYPOINT ["streamlit", "run", "app.py"]
CMD ["--server.port=8501", "--server.address=0.0.0.0", "--server.headless=true"]
