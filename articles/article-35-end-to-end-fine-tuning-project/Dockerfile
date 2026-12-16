FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt lesson.py ./
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch
RUN python lesson.py
EXPOSE 8000
CMD ["python", "lesson.py", "--serve", "--host", "0.0.0.0"]
