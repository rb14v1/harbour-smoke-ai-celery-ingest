import hashlib
import os

from openai import AzureOpenAI

ENV = os.environ


def real():
    # BUILD's smoke run sets the key to "placeholder": no real call there
    return bool(ENV.get("AZURE_OPENAI_ENDPOINT") and ENV.get("AZURE_OPENAI_API_KEY") not in (None, "", "placeholder"))


def _client(deployment_var):
    if not ENV.get(deployment_var):
        raise RuntimeError(f"{deployment_var} is not set")
    client = AzureOpenAI(azure_endpoint=ENV["AZURE_OPENAI_ENDPOINT"], api_key=ENV["AZURE_OPENAI_API_KEY"],
                         api_version=ENV.get("AZURE_OPENAI_API_VERSION") or "2024-10-21")
    return client, ENV[deployment_var]


def embed(text):
    """(vector, embedder): Azure OpenAI when configured, else a deterministic 8-dim hash vector."""
    if not real():
        return [b / 127.5 - 1 for b in hashlib.sha256(text.encode()).digest()[:8]], "fake"
    client, model = _client("AZURE_OPENAI_EMBEDDING_DEPLOYMENT")
    return client.embeddings.create(model=model, input=text).data[0].embedding, "azure_openai"
