# CCTV Avatar Preview

Single-camera real-time preview prototype that detects people and faces, tracks targets briefly, overlays transparent animated-style avatar images, and provides an optional processed video preview. Expression estimation is used only to choose an overlay; the project does not identify people.

## Privacy and configuration

The example configuration contains placeholder values only. Configure your camera address and RTSP port locally, and provide credentials through environment variables. Never commit camera credentials, live addresses, deployment endpoints, logs, recordings, or local run metadata. The preview listener is configurable; keep it on a trusted local interface and put any remote access behind your own authenticated TLS proxy. Recording is disabled by default.

This is a prototype and does not guarantee reliable anonymization. Face detection can miss profiles, occluded faces, and distant people. Validate output in your environment before relying on it for privacy protection.

## Requirements

Python 3.12 is recommended. Install dependencies from `requirements.lock`. The inference model files are not included; obtain the models from their official sources and review their licenses before use. Place the files at the paths referenced by `configs/example.yaml`.

## Run

1. Create a virtual environment and install dependencies.
2. Copy `configs/example.yaml` to a private local configuration file and set camera values.
3. Set `CCTV_RTSP_USERNAME` and `CCTV_RTSP_PASSWORD` in the process environment.
4. Start `app/main.py` with the local configuration options documented by its command-line help.

Avatar PNGs in `assets/avatars/pig-expressions/` are generated project assets.
