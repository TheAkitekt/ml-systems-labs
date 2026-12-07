import numpy as np
from locust import HttpUser, task

PAYLOAD = {"image": np.zeros((28, 28), dtype=np.float32).tolist()}


class InferenceUser(HttpUser):
    @task
    def predict(self):
        self.client.post("/predict", json=PAYLOAD)
