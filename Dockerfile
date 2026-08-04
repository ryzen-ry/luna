# Etapa de compilación
FROM maven:3.9-eclipse-temurin-17 AS build
WORKDIR /app
# Copiar primero el pom y el wrapper para aprovechar la caché de dependencias
COPY pom.xml ./
COPY .mvn .mvn
RUN mvn -B dependency:go-offline -q || true
COPY src ./src
RUN mvn -B -DskipTests package

# Etapa de ejecución
FROM eclipse-temurin:17-jre
WORKDIR /app
COPY --from=build /app/target/luna-0.0.1-SNAPSHOT.jar app.jar

# Límites de memoria pensados para el plan Free de Railway (0.5 GB RAM).
# JavaCV/OpenCV/FFmpeg usan memoria nativa además del heap, así que el heap
# se limita a 256 MB y se recomienda usar 720p + duraciones cortas.
ENV JAVA_OPTS="-XX:+UseG1GC -Xmx256m -Xss512k -XX:MetaspaceSize=128m -XX:MaxMetaspaceSize=192m"

# Railway inyecta la variable PORT; la app escucha ahí (por defecto 8080).
EXPOSE 8080
CMD ["sh", "-c", "java $JAVA_OPTS -Dserver.port=${PORT:-8080} -jar app.jar"]