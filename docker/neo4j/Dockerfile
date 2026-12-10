FROM neo4j:5.26-community
COPY seed/neo4j.dump /seed/neo4j.dump
COPY start.sh /seed/start.sh
RUN chmod +x /seed/start.sh
ENTRYPOINT ["tini", "-g", "--", "/seed/start.sh"]
CMD ["neo4j"]
