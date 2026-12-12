# Context: ./data. Bakes sample documents into the app image.
FROM ai4life-offline/app:29b436d
COPY --chown=appuser:appuser . /app/data
