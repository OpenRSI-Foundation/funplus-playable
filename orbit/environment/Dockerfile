FROM python:3.12.11-slim-bookworm
RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg ca-certificates git \
    && rm -rf /var/lib/apt/lists/* && useradd --create-home --shell /bin/bash user \
    && pip install --no-cache-dir Pillow==11.3.0 huggingface-hub==0.36.0
COPY src /opt/playable/src
COPY task /opt/playable/task
COPY baseline-dev.csv /opt/playable/
COPY assets/dev /opt/playable/public
COPY review.py /opt/
COPY common.py grade.py /opt/playable/
RUN chmod 755 /opt/review.py && cd /opt/playable && python -c "from src.dataset import prepare; from pathlib import Path; prepare(Path('public'),Path('/opt/playable/data'))" \
    && chmod 700 /opt/playable && mkdir /home/user/output && chown user:user /home/user/output
WORKDIR /home/user
# Orbit starts the image's command and attaches its agent afterwards.
CMD ["sleep", "infinity"]
