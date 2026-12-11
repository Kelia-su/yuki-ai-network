FROM python:3.13-slim
WORKDIR /app
COPY deploy/node-browser /app/deploy/node-browser
COPY src /app/src
EXPOSE 8020
ENTRYPOINT ["python", "/app/deploy/node-browser/app.py"]
CMD ["--db", "/data/node.db", "--host", "0.0.0.0", "--port", "8020"]
