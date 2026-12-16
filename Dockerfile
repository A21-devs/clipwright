# clipwright with ffmpeg and every extra except gpu.
#   docker build -t clipwright .
#   docker run --rm -v "$PWD:/work" clipwright "/work/my stream.mp4" -n 6
# The official python image through Docker's mirror on ECR Public: the same image, but pulling it
# doesn't go through Docker Hub's token service, which GitHub's runners got 401s from in Dec 2026.
# Any other copy works too: --build-arg BASE_IMAGE=python:3.12-slim (Docker Hub) or your own mirror
ARG BASE_IMAGE=public.ecr.aws/docker/library/python:3.12-slim
FROM ${BASE_IMAGE}

RUN apt-get update \
    && apt-get install -y --no-install-recommends ffmpeg fonts-dejavu-core \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /src
COPY pyproject.toml README.md LICENSE ./
COPY src ./src
RUN pip install --no-cache-dir ".[transcribe,link,speaker,mcp]"

WORKDIR /work
ENTRYPOINT ["clipwright"]
CMD ["--help"]
