FROM qdrant/qdrant:v1.15.5
COPY seed/document_chunks.snapshot /seed/document_chunks.snapshot
COPY start.sh /seed/start.sh
RUN chmod +x /seed/start.sh
CMD ["/seed/start.sh"]
