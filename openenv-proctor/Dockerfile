FROM python:3.11-slim

# HF Spaces expects the app on port 7860
ENV PORT=7860

# Add a non-root user 'user' with UID 1000 (required for HF Spaces)
RUN useradd -m -u 1000 user

# Set environmental variables for the non-root user
ENV HOME=/home/user \
    PATH=/home/user/.local/bin:$PATH

# Set working directory
WORKDIR /home/user/app

# Install dependencies as root for caching purposes
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Switch to the non-root user
USER user

# Copy the rest of the application files with user ownership
COPY --chown=user . .

# Expose the application port
EXPOSE 7860

# Start the FastAPI application using uvicorn
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "7860"]
