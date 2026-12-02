FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    AGENT_WORKSPACE=/workspace \
    TWIZBOX_AUDIT_LOG=/tmp/twizbox-audit.jsonl

RUN useradd --create-home --uid 1000 agent && mkdir /workspace && chown agent /workspace

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY main.py agent.py rpc.py credentials.py caveats.py minter.py classifier.py verifier.py resources.py ./

USER agent
CMD ["python", "main.py"]
