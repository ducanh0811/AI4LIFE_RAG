FROM neo4j:5.26-community
COPY seed /seed
COPY start.sh /seed/start.sh
RUN chmod +x /seed/start.sh
ENTRYPOINT ["tini", "-g", "--", "/seed/start.sh"]
CMD ["neo4j"]
