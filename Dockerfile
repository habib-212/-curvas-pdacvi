FROM --platform=linux/amd64 pytorch/pytorch:2.4.1-cuda12.1-cudnn9-runtime

ENV PYTHONUNBUFFERED=1

RUN groupadd -r user && useradd -m --no-log-init -r -g user user
USER user

WORKDIR /opt/app

COPY --chown=user:user requirements.txt /opt/app/
RUN python -m pip install --user --no-cache-dir --requirement /opt/app/requirements.txt

COPY --chown=user:user curvas /opt/app/curvas
COPY --chown=user:user inference.py /opt/app/
COPY --chown=user:user checkpoints /opt/app/checkpoints

ENV CURVAS_INPUT_DIR=/input
ENV CURVAS_OUTPUT_DIR=/output
ENV CURVAS_CHECKPOINT_DIR=/opt/app/checkpoints

ENTRYPOINT ["python", "inference.py"]
