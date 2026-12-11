FROM qdrant/qdrant:v1.15.5
COPY seed /seed
COPY start.sh /seed/start.sh
RUN chmod +x /seed/start.sh
ENTRYPOINT []
CMD ["/seed/start.sh"]
