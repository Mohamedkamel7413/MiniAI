"""Load test for the MiniAI Platform API.

Run against a running instance with:
    locust -f tests/load/locustfile.py --host http://localhost:8000

Headless quick check (no web UI, runs for a fixed duration then prints a summary):
    locust -f tests/load/locustfile.py --host http://localhost:8000 \
        --headless -u 20 -r 5 -t 30s --only-summary
"""
import uuid

from locust import HttpUser, between, task


class PlatformUser(HttpUser):
    wait_time = between(0.5, 2.0)

    @task(5)
    def health_check(self):
        self.client.get("/health")

    @task(2)
    def index_document(self):
        doc_id = f"load-test-{uuid.uuid4().hex[:8]}"
        self.client.post(
            "/documents",
            json={
                "doc_id": doc_id,
                "text": "The quick brown fox jumps over the lazy dog. " * 20,
                "metadata": {"source": "locust"},
            },
        )